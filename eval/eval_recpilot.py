# eval/eval_recpilot.py
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "OFF")

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from env.copilot_utils import generate_copilot_chunks
from env.memory_template import build_memory_messages, format_item_meta
from env.metrics_and_parser import (
    compute_ranking_metrics,
    extract_strategy_prompt,
    has_verified_knowledge,
)
from env.rerank_player import FrozenRerankPlayer, build_full_history_guidance


def summarize_rows(
    name: str,
    per_turn: dict[int, list[dict[str, float]]],
    turn_ids: list[int],
    fmt_ok: int = 0,
    none_cnt: int = 0,
    guide_lens: list[int] | None = None,
    total_cnt: int = 0,
) -> dict:
    all_records = [r for rows in per_turn.values() for r in rows]
    n = max(len(all_records), 1)
    row = {
        "method": name,
        "hit": sum(r["hit@k"] for r in all_records) / n,
        "ndcg": sum(r["ndcg@k"] for r in all_records) / n,
        "mrr": sum(r["mrr@k"] for r in all_records) / n,
        "fmt_ok": (fmt_ok / max(total_cnt, 1)) if total_cnt > 0 else 1.0,
        "none_rate": (none_cnt / max(total_cnt, 1)) if total_cnt > 0 else 1.0,
        "avg_len": (sum(guide_lens) / len(guide_lens)) if guide_lens else 0.0,
    }
    for tid in turn_ids:
        rows_t = per_turn.get(tid, [])
        row[f"t{tid}_ndcg"] = sum(r["ndcg@k"] for r in rows_t) / max(len(rows_t), 1)
    return row


def eval_retriever_only(test_eps: list[dict]) -> dict:
    turn_ids = [t["turn"] for t in test_eps[0]["turns"][1:]]
    per_turn: dict[int, list[dict[str, float]]] = defaultdict(list)
    for ep in test_eps:
        for turn in ep["turns"][1:]:
            m = compute_ranking_metrics(turn["candidates"], turn["target_sid"], k=10)
            per_turn[turn["turn"]].append(m)
    return summarize_rows("Retriever Only (Top-10)", per_turn, turn_ids)


def eval_static_rerank(
    name: str,
    player: FrozenRerankPlayer,
    test_eps: list[dict],
    sid2meta: dict[str, dict],
    use_full_history: bool = False,
    full_hist_max_items: int | None = None,
) -> tuple[dict, dict[tuple[int, int], tuple[list[str], dict[str, float]]]]:
    turn_ids = [t["turn"] for t in test_eps[0]["turns"][1:]]
    requests_data = []
    meta_refs = []
    guide_lens: list[int] = []
    for u_idx, ep in enumerate(test_eps):
        for turn in ep["turns"][1:]:
            if use_full_history:
                guidance = build_full_history_guidance(
                    turn["full_hist_sids"], sid2meta, max_items=full_hist_max_items
                )
                guide_lens.append(len(guidance))
            else:
                guidance = "None"
            requests_data.append(
                {
                    "user_id": ep["user_id"],
                    "turn_idx": turn["turn"],
                    "recent_sids": turn["recent_sids"],
                    "candidates": turn["candidates"],
                    "guidance": guidance,
                }
            )
            meta_refs.append((u_idx, turn["turn"], turn["target_sid"]))

    print(f"[{name}] Reranking {len(requests_data)} turns...", flush=True)
    ranked_list = player.rerank_batch(requests_data, sid2meta, top_k=10)
    per_turn: dict[int, list[dict[str, float]]] = defaultdict(list)
    cache: dict[tuple[int, int], tuple[list[str], dict[str, float]]] = {}
    for (u_idx, t_id, tgt), ranked in zip(meta_refs, ranked_list):
        m = compute_ranking_metrics(ranked, tgt, k=10)
        per_turn[t_id].append(m)
        cache[(u_idx, t_id)] = (ranked, m)

    total_cnt = len(meta_refs)
    none_cnt = 0 if use_full_history else total_cnt
    summary = summarize_rows(
        name,
        per_turn,
        turn_ids,
        fmt_ok=total_cnt,
        none_cnt=none_cnt,
        guide_lens=guide_lens,
        total_cnt=total_cnt,
    )
    return summary, cache


@torch.no_grad()
def eval_copilot_rerank(
    name: str,
    copilot_model,
    copilot_tokenizer,
    player: FrozenRerankPlayer,
    test_eps: list[dict],
    sid2meta: dict[str, dict],
    no_mem_cache: dict[tuple[int, int], tuple[list[str], dict[str, float]]],
    batch_size: int = 16,
    max_prompt_len: int = 1536,
    max_new_tokens: int = 420,
    collect_cases: bool = False,
    require_verified: bool = False,
) -> tuple[dict, dict, list[dict]]:
    copilot_model.eval()
    copilot_model.config.use_cache = True
    num_updates = len(test_eps[0]["turns"]) - 1
    turn_ids = [t["turn"] for t in test_eps[0]["turns"][1:]]

    per_turn: dict[int, list[dict[str, float]]] = defaultdict(list)
    active_nm: list[dict[str, float]] = []
    active_gd: list[dict[str, float]] = []
    fmt_ok = 0
    none_cnt = 0
    total_cnt = 0
    guide_lens: list[int] = []
    case_trajs: list[dict] = []

    for start in tqdm(range(0, len(test_eps), batch_size), desc=name):
        batch_eps = test_eps[start : start + batch_size]
        bsz = len(batch_eps)
        prev_memories = [None] * bsz
        prev_top5 = [None] * bsz
        prev_ndcg = [None] * bsz
        prev_hit_rank = [None] * bsz
        batch_traces: list[list[dict]] = [[] for _ in range(bsz)]

        for t in range(num_updates):
            prompts_text = []
            for i, ep in enumerate(batch_eps):
                cur_turn = ep["turns"][t]
                msgs = build_memory_messages(
                    prev_memory=prev_memories[i],
                    turn_idx=t + 1,
                    recent_sids=cur_turn["recent_sids"],
                    actual_sid=cur_turn["target_sid"],
                    sid2meta=sid2meta,
                    prev_top5_sids=prev_top5[i],
                    prev_ndcg=prev_ndcg[i],
                    prev_hit_rank=prev_hit_rank[i],
                )
                prompts_text.append(
                    copilot_tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                )

            gen_out = generate_copilot_chunks(
                model=copilot_model,
                tokenizer=copilot_tokenizer,
                prompts_text=prompts_text,
                gen_batch_size=batch_size,
                max_prompt_len=max_prompt_len,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

            parsed = []
            active_idx = []
            active_reqs = []
            for i, ep in enumerate(batch_eps):
                _, _, mem_text = gen_out[i]
                guide, valid = extract_strategy_prompt(mem_text)
                # Hypothesis-Verify-Confirm 状态门控：首轮仅建假设 (t==0) 或知识库尚无已验证规律时安全弃权，仍保留记忆向后演化
                if require_verified and valid and guide != "None":
                    if t == 0 or not has_verified_knowledge(mem_text):
                        guide = "None"
                parsed.append((mem_text, guide, valid))
                if valid and guide != "None":
                    nxt = ep["turns"][t + 1]
                    active_idx.append(i)
                    active_reqs.append(
                        {
                            "user_id": ep["user_id"],
                            "turn_idx": nxt["turn"],
                            "recent_sids": nxt["recent_sids"],
                            "candidates": nxt["candidates"],
                            "guidance": guide,
                        }
                    )

            guided_map: dict[int, tuple[list[str], dict[str, float]]] = {}
            if active_reqs:
                ranked_batch = player.rerank_batch(active_reqs, sid2meta, top_k=10)
                for i, ranked in zip(active_idx, ranked_batch):
                    tgt = batch_eps[i]["turns"][t + 1]["target_sid"]
                    guided_map[i] = (ranked, compute_ranking_metrics(ranked, tgt, k=10))

            for i in range(bsz):
                u_idx = start + i
                nxt_turn = batch_eps[i]["turns"][t + 1]
                t_id = nxt_turn["turn"]
                mem_text, guide, valid = parsed[i]
                nm_ranked, nm_m = no_mem_cache[(u_idx, t_id)]
                total_cnt += 1

                if not valid:
                    m = {"hit@k": 0.0, "ndcg@k": 0.0, "mrr@k": 0.0, "hit_rank": 0.0}
                    prev_top5[i] = []
                    prev_ndcg[i] = 0.0
                    prev_hit_rank[i] = 0
                elif guide == "None":
                    fmt_ok += 1
                    none_cnt += 1
                    m = nm_m
                    prev_memories[i] = mem_text
                    prev_top5[i] = nm_ranked[:5]
                    prev_ndcg[i] = m["ndcg@k"]
                    prev_hit_rank[i] = int(m["hit_rank"])
                else:
                    fmt_ok += 1
                    guide_lens.append(len(guide))
                    gd_ranked, m = guided_map[i]
                    active_nm.append(nm_m)
                    active_gd.append(m)
                    prev_memories[i] = mem_text
                    prev_top5[i] = gd_ranked[:5]
                    prev_ndcg[i] = m["ndcg@k"]
                    prev_hit_rank[i] = int(m["hit_rank"])

                per_turn[t_id].append(m)

                if collect_cases:
                    batch_traces[i].append(
                        {
                            "eval_turn": t_id,
                            "recent_items": [
                                format_item_meta(s, sid2meta, max_chars=80)
                                for s in nxt_turn["recent_sids"]
                            ],
                            "target_item": format_item_meta(
                                nxt_turn["target_sid"], sid2meta, max_chars=80
                            ),
                            "valid_format": valid,
                            "strategy_prompt": guide,
                            "cheatsheet": mem_text,
                            "no_mem_ndcg": round(nm_m["ndcg@k"], 4),
                            "guided_ndcg": round(m["ndcg@k"], 4),
                            "delta_ndcg": round(m["ndcg@k"] - nm_m["ndcg@k"], 4),
                            "no_mem_rank": int(nm_m["hit_rank"]),
                            "guided_rank": int(m["hit_rank"]),
                        }
                    )

        if collect_cases:
            for i, ep in enumerate(batch_eps):
                total_delta = sum(step["delta_ndcg"] for step in batch_traces[i])
                case_trajs.append(
                    {
                        "method": name,
                        "user_id": ep["user_id"],
                        "total_delta_ndcg": round(total_delta, 4),
                        "turns": batch_traces[i],
                    }
                )

    summary = summarize_rows(
        name,
        per_turn,
        turn_ids,
        fmt_ok=fmt_ok,
        none_cnt=none_cnt,
        guide_lens=guide_lens,
        total_cnt=total_cnt,
    )
    active_diag = {"name": name, "nm": active_nm, "gd": active_gd}
    return summary, active_diag, case_trajs


def summarize_active_diag(d: dict) -> dict:
    cnt = len(d["gd"])
    if cnt == 0:
        return {
            "name": d["name"],
            "active_count": 0,
            "no_mem_ndcg": 0.0,
            "guided_ndcg": 0.0,
            "delta_ndcg": 0.0,
            "no_mem_hit": 0.0,
            "guided_hit": 0.0,
        }
    nm_ndcg = sum(x["ndcg@k"] for x in d["nm"]) / cnt
    gd_ndcg = sum(x["ndcg@k"] for x in d["gd"]) / cnt
    nm_hit = sum(x["hit@k"] for x in d["nm"]) / cnt
    gd_hit = sum(x["hit@k"] for x in d["gd"]) / cnt
    return {
        "name": d["name"],
        "active_count": cnt,
        "no_mem_ndcg": nm_ndcg,
        "guided_ndcg": gd_ndcg,
        "delta_ndcg": gd_ndcg - nm_ndcg,
        "no_mem_hit": nm_hit,
        "guided_hit": gd_hit,
    }


def print_table(rows: list[dict], turn_ids: list[int]):
    turn_cols = " | ".join(f"T{tid} NDCG" for tid in turn_ids)
    header = (
        f"{'Method':<26} | {'Hit@10':>7} | {'NDCG@10':>7} | {'MRR@10':>7} | "
        f"{'FmtOK':>6} | {'None%':>6} | {'AvgLen':>6} | {turn_cols}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in rows:
        t_vals = " | ".join(f"{r[f't{tid}_ndcg']:>7.4f}" for tid in turn_ids)
        print(
            f"{r['method']:<26} | {r['hit']:>7.4f} | {r['ndcg']:>7.4f} | {r['mrr']:>7.4f} | "
            f"{r['fmt_ok']:>6.2f} | {r['none_rate']:>5.1%} | {r['avg_len']:>6.1f} | {t_vals}"
        )
    print("=" * len(header))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="outputs/industrial")
    parser.add_argument("--copilot_model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--lora_path", type=str, default="outputs/recpilot_lora")
    parser.add_argument("--player_model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--player_backend", type=str, default="hf", choices=["hf", "vllm"])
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
        help="送入冻结重排器的候选池大小 M",
    )
    parser.add_argument(
        "--fusion_mode",
        type=str,
        default="rrf",
        choices=["rrf", "llm_only"],
        help="重排输出模式: rrf (协同-语义倒数秩融合) 或 llm_only (纯 LLM 顺序)",
    )
    parser.add_argument("--rrf_llm_weight", type=float, default=0.45)
    parser.add_argument("--rrf_k0", type=float, default=10.0)
    parser.add_argument(
        "--no_verify_gate",
        action="store_true",
        help="关闭额外输出 RecPilot (GRPO + Gate) 假设验证放行门控行",
    )
    parser.add_argument(
        "--full_hist_max_items",
        type=int,
        default=0,
        help="Full History 基线最多保留的历史商品条数 (0 表示不截断完整历史)",
    )
    parser.add_argument("--num_users", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--base_only", action="store_true")
    parser.add_argument("--save_json", type=str, default="", help="保存完整评测指标到 JSON 文件")
    parser.add_argument("--save_cases", type=str, default="", help="保存典型用户记忆演化 Case Study 到 JSON 文件")
    parser.add_argument("--num_cases", type=int, default=10)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    sid2meta = json.loads((data_dir / "sid2meta.json").read_text(encoding="utf-8"))
    test_eps = [
        json.loads(line)
        for line in (data_dir / "test_episodes_cands.jsonl").open("r", encoding="utf-8")
    ][: args.num_users]
    turn_ids = [t["turn"] for t in test_eps[0]["turns"][1:]]

    rows = [eval_retriever_only(test_eps)]
    player = FrozenRerankPlayer(
        model_name_or_path=args.player_model,
        backend=args.player_backend,
        batch_size=args.batch_size,
        recall_prior=args.recall_prior,
        rerank_pool_size=args.rerank_pool_size,
        fusion_mode=args.fusion_mode,
        rrf_llm_weight=args.rrf_llm_weight,
        rrf_k0=args.rrf_k0,
    )

    fh_cap = args.full_hist_max_items if args.full_hist_max_items > 0 else None
    row_nm, no_mem_cache = eval_static_rerank(
        "No Memory (Frozen)", player, test_eps, sid2meta, use_full_history=False
    )
    row_fh, _ = eval_static_rerank(
        "Full History (Frozen)",
        player,
        test_eps,
        sid2meta,
        use_full_history=True,
        full_hist_max_items=fh_cap,
    )
    rows.extend([row_nm, row_fh])

    tokenizer = AutoTokenizer.from_pretrained(args.copilot_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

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

    want_cases = bool(args.save_cases)
    diags = []
    all_cases: list[dict] = []
    row_base, diag_base, cases_base = eval_copilot_rerank(
        "3-Tier Memory (Base)",
        base_model,
        tokenizer,
        player,
        test_eps,
        sid2meta,
        no_mem_cache,
        batch_size=args.batch_size,
        collect_cases=want_cases,
    )
    rows.append(row_base)
    diags.append(diag_base)
    if want_cases:
        all_cases = cases_base

    lora_dir = Path(args.lora_path)
    if not args.base_only and lora_dir.exists():
        from peft import PeftModel

        lora_model = PeftModel.from_pretrained(base_model, str(lora_dir))
        row_grpo, diag_grpo, cases_grpo = eval_copilot_rerank(
            "RecPilot (GRPO LoRA)",
            lora_model,
            tokenizer,
            player,
            test_eps,
            sid2meta,
            no_mem_cache,
            batch_size=args.batch_size,
            collect_cases=want_cases,
            require_verified=False,
        )
        rows.append(row_grpo)
        diags.append(diag_base if False else diag_grpo)
        if want_cases:
            all_cases = cases_grpo

        if not args.no_verify_gate:
            row_gated, diag_gated, cases_gated = eval_copilot_rerank(
                "RecPilot (GRPO + Gate)",
                lora_model,
                tokenizer,
                player,
                test_eps,
                sid2meta,
                no_mem_cache,
                batch_size=args.batch_size,
                collect_cases=want_cases,
                require_verified=True,
            )
            rows.append(row_gated)
            diags.append(diag_gated)
            if want_cases:
                all_cases = cases_gated

    print_table(rows, turn_ids)
    diag_summaries = []
    for d in diags:
        ds = summarize_active_diag(d)
        diag_summaries.append(ds)
        if ds["active_count"] == 0:
            print(f"[Active-Only | {ds['name']}] 0 active interventions.")
            continue
        print(
            f"[Active-Only | {ds['name']}] n={ds['active_count']} | "
            f"NoMem NDCG={ds['no_mem_ndcg']:.4f} Hit={ds['no_mem_hit']:.4f} -> "
            f"Guided NDCG={ds['guided_ndcg']:.4f} Hit={ds['guided_hit']:.4f} "
            f"(Delta NDCG={ds['delta_ndcg']:+.4f})"
        )

    if args.save_json:
        save_path = Path(args.save_json)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": vars(args),
            "turn_ids": turn_ids,
            "summary": rows,
            "active_diagnostics": diag_summaries,
        }
        save_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved evaluation summary JSON to {save_path}")

    if args.save_cases and all_cases:
        cases_path = Path(args.save_cases)
        cases_path.parent.mkdir(parents=True, exist_ok=True)
        ranked_cases = sorted(all_cases, key=lambda c: c["total_delta_ndcg"], reverse=True)
        selected = ranked_cases[: max(1, args.num_cases)]
        cases_path.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved top-{len(selected)} memory evolution case studies to {cases_path}")


if __name__ == "__main__":
    main()
