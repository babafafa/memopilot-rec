# train/train_grpo_recpilot.py
import argparse
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault("USE_HUB_KERNELS", "OFF")

from peft import LoraConfig, PeftModel, get_peft_model
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from env.copilot_utils import generate_copilot_chunks
from env.memory_template import build_memory_messages
from env.metrics_and_parser import (
    STRATEGY_TAG_RE,
    compute_discounted_returns_and_advantages,
    compute_ranking_metrics,
    extract_strategy_prompt,
)
from env.rerank_player import FrozenRerankPlayer


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_completion_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    comp_mask: torch.Tensor,
) -> torch.Tensor:
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]

    active = comp_mask > 0
    if not active.any():
        return torch.zeros_like(comp_mask, dtype=torch.float32)

    active_logits = shift_logits[active].float()
    active_labels = shift_labels[active]
    active_logp = -F.cross_entropy(active_logits, active_labels, reduction="none")
    return torch.zeros_like(comp_mask, dtype=torch.float32).masked_scatter(active, active_logp)


def collate_train_batch(
    batch: list[dict], pad_token_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs = [item["prompt_ids"] + item["completion_ids"] for item in batch]
    max_len = max(len(s) for s in seqs)

    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    comp_mask = torch.zeros((len(batch), max_len - 1), dtype=torch.float32)
    advantages = torch.tensor([item["adv"] for item in batch], dtype=torch.float32)

    for i, item in enumerate(batch):
        p_len = len(item["prompt_ids"])
        c_len = len(item["completion_ids"])
        full = item["prompt_ids"] + item["completion_ids"]
        input_ids[i, : len(full)] = torch.tensor(full, dtype=torch.long)
        attention_mask[i, : len(full)] = 1
        comp_mask[i, p_len - 1 : p_len - 1 + c_len] = 1.0

    return (
        input_ids.to(device),
        attention_mask.to(device),
        comp_mask.to(device),
        advantages.to(device),
    )


def save_lora_checkpoint(model, tokenizer, save_dir: Path):
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="outputs/industrial")
    parser.add_argument("--copilot_model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--player_model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--player_backend", type=str, default="hf", choices=["hf", "vllm"])
    parser.add_argument("--player_batch_size", type=int, default=16)
    parser.add_argument(
        "--recall_prior",
        type=str,
        default="tiered",
        choices=["tiered", "none"],
        help="是否在打散候选中注入三档粗粒度协同召回先验 (tiered / none)",
    )
    parser.add_argument(
        "--rerank_pool_size",
        type=int,
        default=30,
        help="送入冻结重排器的候选池大小 M (从离线缓存候选中截取前 M 个)",
    )
    parser.add_argument(
        "--fusion_mode",
        type=str,
        default="rrf",
        choices=["rrf", "llm_only"],
        help="重排输出模式: rrf (协同-语义倒数秩融合) 或 llm_only (纯 LLM 顺序)",
    )
    parser.add_argument("--rrf_llm_weight", type=float, default=0.85)
    parser.add_argument("--rrf_k0", type=float, default=10.0)
    parser.add_argument(
        "--explore_none_prob",
        type=float,
        default=0.5,
        help="组内未自然采样到 None 弃权时，将末条轨迹设为反事实 None 锚点的探索概率 (0.0 关闭)",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/recpilot_lora")
    parser.add_argument("--resume_from", type=str, default="")
    parser.add_argument("--total_steps", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=25)
    parser.add_argument("--users_per_step", type=int, default=8)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--gamma", type=float, default=0.0, help="0.0 对应 MemoPilot One-step Proxy")
    parser.add_argument("--norm_std", action="store_true", help="开启标准差归一化 (默认按论文 Eq.4 不除 std)")
    parser.add_argument("--action_cost", type=float, default=0.005, help="主动引导微小正则成本，防无意义废话")
    parser.add_argument("--format_penalty", type=float, default=-0.10)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl_beta", type=float, default=0.01)
    parser.add_argument("--rollout_temp", type=float, default=0.85)
    parser.add_argument("--rollout_top_p", type=float, default=0.95)
    parser.add_argument("--max_prompt_len", type=int, default=1536)
    parser.add_argument("--max_new_tokens", type=int, default=420)
    parser.add_argument("--gen_batch_size", type=int, default=16)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument(
        "--filter_hit_only",
        action="store_true",
        help="训练采样时过滤掉所有评测轮均未召回目标的无效 Episode（评测集不变），显著提升有效 GRPO 梯度占比",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sid2meta = json.loads((data_dir / "sid2meta.json").read_text(encoding="utf-8"))
    train_eps = [
        json.loads(line)
        for line in (data_dir / "train_episodes_cands.jsonl").open("r", encoding="utf-8")
    ]
    if args.filter_hit_only:
        raw_cnt = len(train_eps)
        pool_k = args.rerank_pool_size if args.rerank_pool_size > 0 else None
        train_eps = [
            ep
            for ep in train_eps
            if any(
                turn["target_sid"] in (turn["candidates"][:pool_k] if pool_k else turn["candidates"])
                for turn in ep["turns"][1:]
            )
        ]
        print(
            f"[Filter] Kept {len(train_eps)}/{raw_cnt} train episodes with >=1 target hit in pool={args.rerank_pool_size}",
            flush=True,
        )
    random.shuffle(train_eps)

    # 1. 加载可训练 Copilot (3-Tier Memory 模型)
    tokenizer = AutoTokenizer.from_pretrained(args.copilot_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_kwargs = {
        "dtype": torch.bfloat16 if device.type == "cuda" else torch.float32,
        "attn_implementation": "sdpa",
        "trust_remote_code": True,
    }
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["low_cpu_mem_usage"] = False

    base_model = AutoModelForCausalLM.from_pretrained(args.copilot_model, **load_kwargs)
    if "device_map" not in load_kwargs:
        base_model = base_model.to(device)
    if args.resume_from:
        model = PeftModel.from_pretrained(base_model, args.resume_from, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(base_model, lora_cfg)

    model.enable_input_require_grads()
    model.print_trainable_parameters()
    copilot_device = next(model.parameters()).device

    # 2. 加载零 SFT 冻结重排 Player
    player = FrozenRerankPlayer(
        model_name_or_path=args.player_model,
        backend=args.player_backend,
        batch_size=args.player_batch_size,
        recall_prior=args.recall_prior,
        rerank_pool_size=args.rerank_pool_size,
        fusion_mode=args.fusion_mode,
        rrf_llm_weight=args.rrf_llm_weight,
        rrf_k0=args.rrf_k0,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    warmup_steps = max(5, int(args.total_steps * 0.1))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=args.total_steps
    )

    ep_cursor = 0
    num_updates = len(train_eps[0]["turns"]) - 1  # Turns 1..T-1 更新记忆，评测 Turns 2..T

    print(
        f"Starting 3-Tier MemoPilot-Rec GRPO | steps={args.total_steps} | "
        f"users={args.users_per_step} x G={args.group_size} | gamma={args.gamma} | "
        f"norm_std={args.norm_std} | backend={args.player_backend} | "
        f"prior={args.recall_prior} | pool={args.rerank_pool_size} | "
        f"fusion={args.fusion_mode}(w={args.rrf_llm_weight}) | explore_none={args.explore_none_prob}",
        flush=True,
    )

    for step in range(1, args.total_steps + 1):
        t_rollout_start = time.time()
        if ep_cursor + args.users_per_step > len(train_eps):
            random.shuffle(train_eps)
            ep_cursor = 0
        batch_eps = train_eps[ep_cursor : ep_cursor + args.users_per_step]
        ep_cursor += args.users_per_step

        U = len(batch_eps)
        G = args.group_size

        prev_memories = [[None] * G for _ in range(U)]
        prev_top5 = [[None] * G for _ in range(U)]
        prev_ndcg = [[None] * G for _ in range(U)]
        prev_hit_rank = [[None] * G for _ in range(U)]

        turn_records: list[list[list[dict]]] = []
        step_net_r: list[float] = []
        step_ndcg: list[float] = []
        step_hits: list[float] = []
        fmt_ok_cnt = 0
        none_cnt = 0
        total_trans = 0
        total_groups = U * num_updates

        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True

        for t in range(num_updates):
            prompts_text: list[str] = []
            for u, ep in enumerate(batch_eps):
                cur_turn = ep["turns"][t]
                for g in range(G):
                    msgs = build_memory_messages(
                        prev_memory=prev_memories[u][g],
                        turn_idx=t + 1,
                        recent_sids=cur_turn["recent_sids"],
                        actual_sid=cur_turn["target_sid"],
                        sid2meta=sid2meta,
                        prev_top5_sids=prev_top5[u][g],
                        prev_ndcg=prev_ndcg[u][g],
                        prev_hit_rank=prev_hit_rank[u][g],
                    )
                    prompts_text.append(
                        tokenizer.apply_chat_template(
                            msgs, tokenize=False, add_generation_prompt=True
                        )
                    )

            gen_results = generate_copilot_chunks(
                model=model,
                tokenizer=tokenizer,
                prompts_text=prompts_text,
                gen_batch_size=args.gen_batch_size,
                max_prompt_len=args.max_prompt_len,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.rollout_temp,
                top_p=args.rollout_top_p,
            )

            # 1) 组内共享 No Memory 重排基准
            nm_requests = []
            for u, ep in enumerate(batch_eps):
                nxt = ep["turns"][t + 1]
                nm_requests.append(
                    {
                        "user_id": ep["user_id"],
                        "turn_idx": nxt["turn"],
                        "recent_sids": nxt["recent_sids"],
                        "candidates": nxt["candidates"],
                        "guidance": "None",
                    }
                )
            nm_ranked_list = player.rerank_batch(nm_requests, sid2meta, top_k=10)
            nm_metrics = [
                compute_ranking_metrics(nm_ranked_list[u], batch_eps[u]["turns"][t + 1]["target_sid"], k=10)
                for u in range(U)
            ]

            # 2) 解析 Copilot 输出（支持反事实 None 弃权锚点探索），批量重排所有主动策略轨迹
            parsed_grid = []
            active_keys: list[tuple[int, int]] = []
            active_requests: list[dict] = []
            for u, ep in enumerate(batch_eps):
                nxt = ep["turns"][t + 1]
                row = []
                for g in range(G):
                    p_ids, c_ids, mem_text = gen_results[u * G + g]
                    guide, valid = extract_strategy_prompt(mem_text)
                    row.append((p_ids, c_ids, mem_text, guide, valid))

                has_none = any(v and gd == "None" for (_, _, _, gd, v) in row)
                if (
                    not has_none
                    and G >= 2
                    and args.explore_none_prob > 0.0
                    and random.random() < args.explore_none_prob
                ):
                    for rev_g in range(G - 1, -1, -1):
                        p_ids_g, _, mem_text_g, _, valid_g = row[rev_g]
                        if valid_g:
                            mem_none = STRATEGY_TAG_RE.sub(
                                "<final_strategy_prompt>\nNone\n</final_strategy_prompt>",
                                mem_text_g,
                                count=1,
                            )
                            guide_n, valid_n = extract_strategy_prompt(mem_none)
                            if valid_n and guide_n == "None":
                                c_ids_n = tokenizer.encode(mem_none, add_special_tokens=False)
                                if tokenizer.eos_token_id is not None:
                                    c_ids_n = c_ids_n + [tokenizer.eos_token_id]
                                row[rev_g] = (p_ids_g, c_ids_n, mem_none, "None", True)
                            break

                for g in range(G):
                    _, _, _, guide, valid = row[g]
                    if valid and guide != "None":
                        active_keys.append((u, g))
                        active_requests.append(
                            {
                                "user_id": ep["user_id"],
                                "turn_idx": nxt["turn"],
                                "recent_sids": nxt["recent_sids"],
                                "candidates": nxt["candidates"],
                                "guidance": guide,
                            }
                        )
                parsed_grid.append(row)

            guided_map: dict[tuple[int, int], tuple[list[str], dict[str, float]]] = {}
            if active_requests:
                guided_ranked = player.rerank_batch(active_requests, sid2meta, top_k=10)
                for (u, g), ranked_sids in zip(active_keys, guided_ranked):
                    tgt = batch_eps[u]["turns"][t + 1]["target_sid"]
                    guided_map[(u, g)] = (ranked_sids, compute_ranking_metrics(ranked_sids, tgt, k=10))

            # 3) 汇总奖励并推进滚动记忆
            cur_turn_records: list[list[dict]] = []
            for u in range(U):
                nm_ranked = nm_ranked_list[u]
                nm_m = nm_metrics[u]
                user_records: list[dict] = []
                for g in range(G):
                    p_ids, c_ids, mem_text, guide, valid = parsed_grid[u][g]
                    total_trans += 1
                    if not valid:
                        net_r = args.format_penalty
                        ndcg_val = 0.0
                        hit_val = 0.0
                        hit_rank_val = 0
                        top5_out = []
                    elif guide == "None":
                        fmt_ok_cnt += 1
                        none_cnt += 1
                        net_r = 0.0
                        ndcg_val = nm_m["ndcg@k"]
                        hit_val = nm_m["hit@k"]
                        hit_rank_val = int(nm_m["hit_rank"])
                        top5_out = nm_ranked[:5]
                    else:
                        fmt_ok_cnt += 1
                        gd_ranked, gd_m = guided_map[(u, g)]
                        ndcg_val = gd_m["ndcg@k"]
                        hit_val = gd_m["hit@k"]
                        hit_rank_val = int(gd_m["hit_rank"])
                        top5_out = gd_ranked[:5]
                        net_r = (ndcg_val - nm_m["ndcg@k"]) - args.action_cost

                    step_net_r.append(net_r)
                    step_ndcg.append(ndcg_val)
                    step_hits.append(hit_val)

                    if valid:
                        prev_memories[u][g] = mem_text
                    prev_top5[u][g] = top5_out
                    prev_ndcg[u][g] = ndcg_val
                    prev_hit_rank[u][g] = hit_rank_val

                    user_records.append(
                        {"prompt_ids": p_ids, "completion_ids": c_ids, "reward": net_r}
                    )
                cur_turn_records.append(user_records)
            turn_records.append(cur_turn_records)

        # Popoviciu 上界: 若组内排名完全无变化、仅相差 action_cost，则 std <= 0.5 * action_cost；
        # 设 min_std = max(1e-6, action_cost * 0.8) 精确剔除无真实 NDCG 变化的平局组，防止模型坍缩为全 None
        min_std_thresh = max(1e-6, args.action_cost * 0.8)
        train_samples, active_groups, step_returns = compute_discounted_returns_and_advantages(
            turn_records, gamma=args.gamma, norm_std=args.norm_std, min_std=min_std_thresh
        )

        t_rollout = time.time() - t_rollout_start
        torch.cuda.empty_cache()

        t_train_start = time.time()
        avg_loss = 0.0
        avg_kl = 0.0
        if train_samples:
            model.train()
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
            optimizer.zero_grad(set_to_none=True)

            random.shuffle(train_samples)
            num_train_samples = len(train_samples)
            loss_sum = 0.0
            kl_sum = 0.0

            for start in range(0, num_train_samples, args.train_batch_size):
                mb = train_samples[start : start + args.train_batch_size]
                input_ids, attn_mask, comp_mask, advs = collate_train_batch(
                    mb, tokenizer.pad_token_id, copilot_device
                )

                cur_logp = compute_completion_logprobs(model, input_ids, attn_mask, comp_mask)
                with torch.no_grad():
                    with model.disable_adapter():
                        ref_logp = compute_completion_logprobs(
                            model, input_ids, attn_mask, comp_mask
                        )

                log_ratio = (ref_logp - cur_logp).clamp(-20.0, 20.0)
                kl_per_tok = (torch.exp(log_ratio) - log_ratio - 1.0) * comp_mask
                pg_per_tok = -(advs.unsqueeze(1) * cur_logp) * comp_mask

                seq_lens = comp_mask.sum(dim=1).clamp(min=1.0)
                per_seq_kl = kl_per_tok.sum(dim=1) / seq_lens
                per_seq_pg = pg_per_tok.sum(dim=1) / seq_lens

                mb_loss = (per_seq_pg + args.kl_beta * per_seq_kl).sum() / num_train_samples
                mb_loss.backward()

                loss_sum += float(mb_loss.item())
                kl_sum += float(per_seq_kl.sum().item()) / num_train_samples

            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            scheduler.step()
            avg_loss = loss_sum
            avg_kl = kl_sum

        t_train = time.time() - t_train_start

        mean_net = sum(step_net_r) / max(total_trans, 1)
        mean_ret = sum(step_returns) / max(len(step_returns), 1)
        mean_ndcg = sum(step_ndcg) / max(total_trans, 1)
        mean_hit = sum(step_hits) / max(total_trans, 1)
        fmt_ok_rate = fmt_ok_cnt / max(total_trans, 1)
        none_rate = none_cnt / max(total_trans, 1)

        print(
            f"[Step {step:03d}/{args.total_steps}] "
            f"loss={avg_loss:+.4f} kl={avg_kl:.4f} | "
            f"NetR={mean_net:+.4f} Ret={mean_ret:+.4f} | NDCG@10={mean_ndcg:.4f} | Hit@10={mean_hit:.4f} | "
            f"FmtOK={fmt_ok_rate:.2f} | None%={none_rate:.2f} | "
            f"ActGrp={active_groups:02d}/{total_groups} | "
            f"rollout={t_rollout:.1f}s train={t_train:.1f}s",
            flush=True,
        )

        if args.save_every > 0 and step % args.save_every == 0:
            save_lora_checkpoint(model, tokenizer, out_dir / f"checkpoint-{step}")

    save_lora_checkpoint(model, tokenizer, out_dir)
    print(f"Saved final RecPilot LoRA to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
