# env/rerank_player.py
from concurrent.futures import ThreadPoolExecutor
import os
import random
import re
from typing import Sequence

os.environ.setdefault("USE_HUB_KERNELS", "OFF")

import requests
import torch

from env.memory_template import format_item_meta

RERANK_SYSTEM_PROMPT = (
    "You are a frozen recommendation reranker. "
    "Given the user's recent items, an optional strategy guidance from a memory copilot, "
    "and a numbered list of candidate products (whose display order is randomized), "
    "rank the best 10 candidate numbers from most likely to least likely. "
    "Output ONLY the 10 candidate numbers as a comma-separated list inside brackets, e.g. [7, 14, 2, 19, 5, 1, 11, 8, 3, 20]."
)

RERANK_PRIOR_SYSTEM_PROMPT = (
    "You are a frozen recommendation reranker. "
    "Given the user's recent items, an optional strategy guidance from a memory copilot, "
    "and a numbered list of candidate products, rank the best 10 candidate numbers from most likely to least likely. "
    "Note: candidate display numbers [1..N] are randomized so position carries no signal, whereas [CF-Prior: High/Medium/Exploratory] "
    "reflects coarse collaborative-filtering confidence from the upstream retriever. Combine CF-Prior with item semantics and strategy guidance. "
    "Output ONLY the 10 candidate numbers as a comma-separated list inside brackets, e.g. [7, 14, 2, 19, 5, 1, 11, 8, 3, 20]."
)


def format_recall_tier(orig_rank_1based: int) -> str:
    """将原始召回名次映射为三档粗粒度协同置信标签，保留协同先验且不泄露精确顺序。"""
    if orig_rank_1based <= 5:
        return "High"
    if orig_rank_1based <= 15:
        return "Medium"
    return "Exploratory"


def build_shuffled_recall_tiers(fallback_order: Sequence[int]) -> list[str]:
    """根据 fallback_order (orig_idx -> shuffled_1based) 反推出打散后每个槽位的协同先验档位。"""
    tiers = ["Exploratory"] * len(fallback_order)
    for orig_idx, shuf_1based in enumerate(fallback_order):
        if 1 <= shuf_1based <= len(fallback_order):
            tiers[shuf_1based - 1] = format_recall_tier(orig_idx + 1)
    return tiers


def shuffle_candidates_deterministically(
    candidates: Sequence[str],
    user_id: str,
    turn_idx: int,
) -> tuple[list[str], list[int]]:
    """
    按 (user_id, turn_idx) 固定种子打乱候选顺序，消除大模型对召回原排名的位置偏置，
    并保证同一用户同一轮的 No Memory 与所有引导轨迹看到完全相同的编号。
    返回: (shuffled_sids, retriever_order_in_shuffled_indices_1_based)
    """
    n = len(candidates)
    indexed = list(enumerate(candidates))
    rng = random.Random(f"{user_id}::turn_{turn_idx}")
    rng.shuffle(indexed)
    shuffled_sids = [sid for _, sid in indexed]
    orig_pos_to_new_1based = {orig_idx: new_idx + 1 for new_idx, (orig_idx, _) in enumerate(indexed)}
    fallback_order = [orig_pos_to_new_1based[i] for i in range(n)]
    return shuffled_sids, fallback_order


def build_rerank_messages(
    recent_sids: list[str],
    shuffled_cands: list[str],
    guidance: str,
    sid2meta: dict[str, dict],
    recall_tiers: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    lines = ["[Recent Items (oldest to newest)]:"]
    for s in recent_sids:
        lines.append(f"  - {format_item_meta(s, sid2meta, max_chars=95)}")

    if guidance and guidance != "None":
        lines.append(f"[Memory Strategy Guidance]: {guidance}")
    else:
        lines.append("[Memory Strategy Guidance]: None")

    use_tiers = recall_tiers is not None and len(recall_tiers) == len(shuffled_cands)
    lines.append(f"[Candidate Products (1 to {len(shuffled_cands)})]:")
    for idx, s in enumerate(shuffled_cands, start=1):
        meta_txt = format_item_meta(s, sid2meta, max_chars=85)
        if use_tiers:
            lines.append(f"  [{idx}] [CF-Prior: {recall_tiers[idx - 1]}] {meta_txt}")
        else:
            lines.append(f"  [{idx}] {meta_txt}")

    lines.append("Select and rank the Top-10 candidate numbers (1-based) as [n1, n2, ..., n10]:")
    sys_prompt = RERANK_PRIOR_SYSTEM_PROMPT if use_tiers else RERANK_SYSTEM_PROMPT
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "\n".join(lines)},
    ]


def build_full_history_guidance(
    full_hist_sids: list[str],
    sid2meta: dict[str, dict],
    max_items: int | None = None,
) -> str:
    """用于 Full History 基线：把完整历史商品标题直接塞给 Player 重排（默认不截断以真实暴露长历史膨胀）。"""
    hist = full_hist_sids[-max_items:] if (max_items is not None and max_items > 0) else full_hist_sids
    items_str = "; ".join(format_item_meta(s, sid2meta, max_chars=60) for s in hist)
    return f"Full chronological user history: {items_str}"


def parse_ranked_indices(
    text: str,
    num_candidates: int,
    top_k: int = 10,
    fallback_order: list[int] | None = None,
) -> list[int]:
    """从重排回复中提取 1-based 候选编号并去重，不足 top_k 时按 fallback_order 补齐。"""
    limit = min(top_k, num_candidates)
    if limit <= 0:
        return []

    picked: list[int] = []
    seen: set[int] = set()
    for tok in re.findall(r"\d+", text or ""):
        idx = int(tok)
        if 1 <= idx <= num_candidates and idx not in seen:
            seen.add(idx)
            picked.append(idx)
            if len(picked) >= limit:
                return picked

    order = fallback_order if fallback_order else list(range(1, num_candidates + 1))
    for idx in order:
        if 1 <= idx <= num_candidates and idx not in seen:
            seen.add(idx)
            picked.append(idx)
            if len(picked) >= limit:
                break
    return picked


def rrf_fuse_rankings(
    orig_cands: Sequence[str],
    llm_full_sids: Sequence[str],
    top_k: int = 10,
    llm_weight: float = 0.85,
    rrf_k0: float = 10.0,
) -> list[str]:
    """
    倒数秩融合 (Reciprocal Rank Fusion, RRF)：
    结合上游生成式召回的精细协同排位 r_ret 与下游冻结 LLM 的语义重排位 r_llm：
      Score(s) = 1 / (k0 + r_ret) + llm_weight * (1 / (k0 + r_llm))
    既保护头部高置信协同候选不被盲目打乱降权，又允许 LLM+记忆高置信选中的中后段候选冲进 Top-10。
    """
    limit = min(top_k, len(orig_cands))
    if limit <= 0:
        return []

    ret_rank = {sid: r for r, sid in enumerate(orig_cands, start=1)}
    llm_rank = {sid: r for r, sid in enumerate(llm_full_sids, start=1)}
    big_rank = len(orig_cands) + 10

    scored = []
    for sid in orig_cands:
        r_ret = ret_rank.get(sid, big_rank)
        r_llm = llm_rank.get(sid, big_rank)
        score = (1.0 / (rrf_k0 + r_ret)) + llm_weight * (1.0 / (rrf_k0 + r_llm))
        scored.append((-score, r_llm, r_ret, sid))

    scored.sort()
    return [sid for _, _, _, sid in scored[:limit]]


class FrozenRerankPlayer:
    """原生零 SFT 冻结通用大模型重排器（支持本地 HF 批量推理或远程 vLLM Chat 服务）。"""

    def __init__(
        self,
        model_name_or_path: str,
        backend: str = "hf",
        vllm_url: str | None = None,
        batch_size: int = 16,
        max_prompt_len: int = 1536,
        max_new_tokens: int = 64,
        max_workers: int = 16,
        device_map: str = "auto",
        recall_prior: str = "tiered",
        rerank_pool_size: int = 30,
        fusion_mode: str = "rrf",
        rrf_llm_weight: float = 0.85,
        rrf_k0: float = 10.0,
    ):
        if recall_prior not in ("tiered", "none"):
            raise ValueError(f"Unsupported recall_prior: {recall_prior} (expected 'tiered' or 'none')")
        if fusion_mode not in ("rrf", "llm_only"):
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode} (expected 'rrf' or 'llm_only')")
        self.model_name = model_name_or_path
        self.backend = backend
        self.vllm_url = vllm_url or os.environ.get(
            "RECPILOT_PLAYER_URL", "http://localhost:8000/v1/chat/completions"
        )
        self.batch_size = batch_size
        self.max_prompt_len = max_prompt_len
        self.max_new_tokens = max_new_tokens
        self.max_workers = max_workers
        self.recall_prior = recall_prior
        self.rerank_pool_size = rerank_pool_size
        self.fusion_mode = fusion_mode
        self.rrf_llm_weight = rrf_llm_weight
        self.rrf_k0 = rrf_k0

        if self.backend == "hf":
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name_or_path, trust_remote_code=True
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            load_kwargs = {
                "dtype": torch.bfloat16 if device.type == "cuda" else torch.float32,
                "attn_implementation": "sdpa",
                "trust_remote_code": True,
            }
            if device_map != "auto" or (device.type == "cuda" and torch.cuda.device_count() > 1):
                load_kwargs["device_map"] = device_map
            else:
                load_kwargs["low_cpu_mem_usage"] = False

            self.model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path, **load_kwargs
            )
            if "device_map" not in load_kwargs:
                self.model = self.model.to(device)
            self.model.eval()
            self.model.config.use_cache = True
        elif self.backend == "vllm":
            self.tokenizer = None
            self.model = None
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    @torch.no_grad()
    def _generate_texts_hf(self, messages_list: list[list[dict[str, str]]]) -> list[str]:
        prompts = [
            self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            for msgs in messages_list
        ]
        outputs: list[str] = []
        device = next(self.model.parameters()).device
        for start in range(0, len(prompts), self.batch_size):
            chunk = prompts[start : start + self.batch_size]
            enc = self.tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_prompt_len,
            ).to(device)
            gen_out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                top_k=None,
                top_p=None,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            in_w = enc["input_ids"].shape[1]
            for i in range(len(chunk)):
                outputs.append(
                    self.tokenizer.decode(gen_out[i, in_w:], skip_special_tokens=True)
                )
        return outputs

    def _generate_texts_vllm(self, messages_list: list[list[dict[str, str]]]) -> list[str]:
        def _call(msgs):
            resp = requests.post(
                self.vllm_url,
                json={
                    "model": self.model_name,
                    "messages": msgs,
                    "max_tokens": self.max_new_tokens,
                    "temperature": 0.0,
                },
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

        with ThreadPoolExecutor(max_workers=min(self.max_workers, max(1, len(messages_list)))) as pool:
            return list(pool.map(_call, messages_list))

    def rerank_batch(
        self,
        requests_data: list[dict],
        sid2meta: dict[str, dict],
        top_k: int = 10,
    ) -> list[list[str]]:
        """
        requests_data 每项包含:
          - user_id: str
          - turn_idx: int
          - recent_sids: list[str]
          - candidates: list[str]
          - guidance: str
        返回每项重排后的 top_k SID 列表。
        """
        if not requests_data:
            return []

        prepared = []
        messages_list = []
        for req in requests_data:
            raw_cands = req["candidates"]
            cands = (
                raw_cands[: self.rerank_pool_size]
                if self.rerank_pool_size and self.rerank_pool_size > 0
                else raw_cands
            )
            if not cands:
                prepared.append(([], [], []))
                messages_list.append(None)
                continue
            shuffled, fallback = shuffle_candidates_deterministically(
                cands, req["user_id"], req["turn_idx"]
            )
            tiers = build_shuffled_recall_tiers(fallback) if self.recall_prior == "tiered" else None
            prepared.append((cands, shuffled, fallback))
            messages_list.append(
                build_rerank_messages(
                    req["recent_sids"],
                    shuffled,
                    req["guidance"],
                    sid2meta,
                    recall_tiers=tiers,
                )
            )

        valid_indices = [i for i, m in enumerate(messages_list) if m is not None]
        valid_msgs = [messages_list[i] for i in valid_indices]
        if valid_msgs:
            if self.backend == "hf":
                raw_texts = self._generate_texts_hf(valid_msgs)
            else:
                raw_texts = self._generate_texts_vllm(valid_msgs)
        else:
            raw_texts = []

        text_by_idx = {idx: txt for idx, txt in zip(valid_indices, raw_texts)}
        results: list[list[str]] = []
        for i, (orig_cands, shuffled, fallback) in enumerate(prepared):
            if not shuffled:
                results.append([])
                continue
            ranked_all_1based = parse_ranked_indices(
                text_by_idx[i],
                num_candidates=len(shuffled),
                top_k=len(shuffled),
                fallback_order=fallback,
            )
            llm_full_sids = [shuffled[idx - 1] for idx in ranked_all_1based]
            if self.fusion_mode == "rrf":
                results.append(
                    rrf_fuse_rankings(
                        orig_cands,
                        llm_full_sids,
                        top_k=top_k,
                        llm_weight=self.rrf_llm_weight,
                        rrf_k0=self.rrf_k0,
                    )
                )
            else:
                results.append(llm_full_sids[:top_k])
        return results
