# env/metrics_and_parser.py
import math
import re
from typing import Sequence

CHEATSHEET_RE = re.compile(r"<cheatsheet>.*?</cheatsheet>", re.DOTALL)
STRATEGY_TAG_RE = re.compile(
    r"<final_strategy_prompt>\s*(.*?)\s*</final_strategy_prompt>", re.DOTALL
)
KB_BLOCK_RE = re.compile(r"<knowledge_base>(.*?)</knowledge_base>", re.DOTALL | re.IGNORECASE)
KB_STATUS_RE = re.compile(r"<status>\s*(.*?)\s*</status>", re.DOTALL | re.IGNORECASE)
KB_MULTI_OBS_RE = re.compile(r"\b(?:Obs\s*:\s*(?:[2-9]|\d{2,})|Succ\s*:\s*(?:[1-9]|\d{2,}))\b", re.IGNORECASE)
SID_TOKEN_LEAK_RE = re.compile(r"<[a-d]_\d+>")


def has_verified_knowledge(mem_text: str) -> bool:
    """
    检查 3-Tier <cheatsheet> 的 <knowledge_base> 中是否存在经过跨轮验证的规律：
    - 至少一个条目状态升级为 Verified / Confirmed（排除原模板占位符 Hypothesis|Verified|Confirmed）；
    - 或证据计数达到多轮观测/成功命中（Obs >= 2 或 Succ >= 1）。
    """
    if not mem_text:
        return False
    kb_match = KB_BLOCK_RE.search(mem_text)
    if not kb_match:
        return False
    kb_text = kb_match.group(1)
    for m in KB_STATUS_RE.finditer(kb_text):
        st = m.group(1).strip().lower()
        if "hypothesis|verified" in st:
            continue
        if re.search(r"\b(verified|confirmed)\b", st):
            return True
    if KB_MULTI_OBS_RE.search(kb_text):
        return True
    return False


def extract_strategy_prompt(mem_text: str, max_chars: int = 500) -> tuple[str, bool]:
    """
    严格解析 3-Tier <cheatsheet> 中的 <final_strategy_prompt>：
    - 必须完整包含 <cheatsheet> 与 <final_strategy_prompt> 标签；
    - 允许 'None' 安全弃权；
    - 非 None 时不得为空、不得超出字数预算、不得泄露原始 <a_x> SID token。
    """
    if not mem_text:
        return "", False
    cs_match = CHEATSHEET_RE.search(mem_text)
    if not cs_match:
        return "", False
    tag_match = STRATEGY_TAG_RE.search(cs_match.group(0))
    if not tag_match:
        return "", False

    guide = " ".join(tag_match.group(1).strip().split())
    if not guide:
        return "", False
    if guide.lower() == "none":
        return "None", True
    if len(guide) > max_chars:
        return "", False
    if SID_TOKEN_LEAK_RE.search(guide):
        return "", False
    return guide, True


def compute_ranking_metrics(
    ranked_sids: Sequence[str],
    target_sid: str,
    k: int = 10,
) -> dict[str, float]:
    """在重排结果前 k 名上计算 Hit@k、NDCG@k、MRR@k 与命中名次。"""
    unique_top: list[str] = []
    seen: set[str] = set()
    for sid in ranked_sids:
        if sid and sid not in seen:
            seen.add(sid)
            unique_top.append(sid)
            if len(unique_top) >= k:
                break

    hit = 0.0
    ndcg = 0.0
    mrr = 0.0
    hit_rank = 0.0
    for rank, sid in enumerate(unique_top, start=1):
        if sid == target_sid:
            hit = 1.0
            ndcg = 1.0 / math.log2(rank + 1)
            mrr = 1.0 / rank
            hit_rank = float(rank)
            break

    return {
        "hit@k": hit,
        "ndcg@k": ndcg,
        "mrr@k": mrr,
        "hit_rank": hit_rank,
        "uniq_count": float(len(unique_top)),
    }


def compute_discounted_returns_and_advantages(
    turn_records: list[list[list[dict]]],
    gamma: float = 0.0,
    norm_std: bool = False,
    min_std: float = 1e-6,
) -> tuple[list[dict], int, list[float]]:
    """
    沿每条 (u, g) 多轮轨迹反向计算回报（gamma=0.0 对应 MemoPilot 原论文 One-step Proxy），
    再在同用户同轮次的 G 条轨迹内计算 Advantage（norm_std=False 对应原论文 Eq. 4）。
    """
    num_updates = len(turn_records)
    if num_updates == 0:
        return [], 0, []

    num_users = len(turn_records[0])
    group_size = len(turn_records[0][0])

    returns = [[[0.0] * group_size for _ in range(num_users)] for _ in range(num_updates)]
    all_returns: list[float] = []
    for u in range(num_users):
        for g in range(group_size):
            running = 0.0
            for t in range(num_updates - 1, -1, -1):
                running = turn_records[t][u][g]["reward"] + gamma * running
                returns[t][u][g] = running
                all_returns.append(running)

    train_samples: list[dict] = []
    active_groups = 0
    for t in range(num_updates):
        for u in range(num_users):
            group_rets = returns[t][u]
            mean_r = sum(group_rets) / group_size
            var_r = sum((r - mean_r) ** 2 for r in group_rets) / group_size
            std_r = math.sqrt(var_r)
            if std_r < min_std:
                continue

            active_groups += 1
            for g in range(group_size):
                rec = turn_records[t][u][g]
                if norm_std:
                    adv = (group_rets[g] - mean_r) / (std_r + 1e-6)
                else:
                    adv = group_rets[g] - mean_r
                adv = max(min(adv, 5.0), -5.0)
                train_samples.append(
                    {
                        "prompt_ids": rec["prompt_ids"],
                        "completion_ids": rec["completion_ids"],
                        "adv": adv,
                    }
                )

    return train_samples, active_groups, all_returns
