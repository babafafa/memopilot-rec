# data/build_episodes.py
import argparse
import ast
import json
from pathlib import Path

import pandas as pd


def _parse_list_cell(val) -> list:
    if isinstance(val, list):
        return val
    return ast.literal_eval(str(val))


def _dedup_adjacent(seq: list) -> list:
    out = []
    for x in seq:
        if not out or out[-1] != x:
            out.append(x)
    return out


def load_sid_metadata(minirec_dir: Path, category: str) -> tuple[dict[str, dict], list[str]]:
    """从 MiniOneRec 的 item.json / index.json / info/*.txt 加载完整商品元信息与合法 SID 列表。"""
    index_dir = minirec_dir / "data" / "Amazon" / "index"
    info_dir = minirec_dir / "data" / "Amazon" / "info"

    item_json_path = index_dir / f"{category}.item.json"
    index_json_path = index_dir / f"{category}.index.json"

    items = json.loads(item_json_path.read_text(encoding="utf-8"))
    item_to_tokens = json.loads(index_json_path.read_text(encoding="utf-8"))

    sid2meta: dict[str, dict] = {}
    for item_id, tokens in item_to_tokens.items():
        sid = "".join(tokens)
        meta = items.get(str(item_id), {})
        desc_raw = meta.get("description", "")
        if isinstance(desc_raw, str) and desc_raw.startswith("[") and desc_raw.endswith("]"):
            try:
                parsed = ast.literal_eval(desc_raw)
                desc_raw = parsed[0] if parsed else ""
            except Exception:
                pass
        elif isinstance(desc_raw, list):
            desc_raw = desc_raw[0] if desc_raw else ""

        title = str(meta.get("title", f"Item_{item_id}")).strip()
        brand = str(meta.get("brand", "")).strip()
        cats = str(meta.get("categories", "")).strip()
        desc = str(desc_raw or "").strip()

        if sid not in sid2meta:
            sid2meta[sid] = {
                "item_id": str(item_id),
                "title": title,
                "brand": brand,
                "categories": cats,
                "description": desc,
            }

    info_files = sorted(info_dir.glob(f"{category}*.txt"))
    if not info_files:
        raise FileNotFoundError(f"No info file found under {info_dir} for {category}")

    valid_sids_seen: set[str] = set()
    valid_sids: list[str] = []
    with info_files[0].open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if not parts or not parts[0].strip():
                continue
            sid = parts[0].strip()
            if sid not in valid_sids_seen:
                valid_sids_seen.add(sid)
                valid_sids.append(sid)
            if sid not in sid2meta and len(parts) >= 2:
                sid2meta[sid] = {
                    "item_id": parts[2].strip() if len(parts) >= 3 else "",
                    "title": parts[1].strip(),
                    "brand": "",
                    "categories": "",
                    "description": "",
                }

    return sid2meta, valid_sids


def extract_episodes_from_csv(
    csv_path: Path,
    init_hist_len: int = 2,
    num_turns: int = 4,
    recent_window: int = 2,
    dedup_adjacent: bool = True,
) -> list[dict]:
    """从 MiniOneRec CSV 提取每个用户最长交互序列并切分为多轮 Episode。"""
    df = pd.read_csv(csv_path)
    user_longest: dict[str, list[str]] = {}

    for _, row in df.iterrows():
        uid = str(row["user_id"])
        hist_sids = _parse_list_cell(row["history_item_sid"])
        seq = list(hist_sids) + [str(row["item_sid"]).strip()]
        if dedup_adjacent:
            seq = _dedup_adjacent(seq)
        if uid not in user_longest or len(seq) > len(user_longest[uid]):
            user_longest[uid] = seq

    min_len = init_hist_len + num_turns
    episodes: list[dict] = []
    for uid in sorted(user_longest.keys()):
        seq = user_longest[uid]
        if len(seq) < min_len:
            continue
        window = seq[-min_len:]
        prefix = seq[:-min_len]
        turns = []
        for t in range(num_turns):
            idx = init_hist_len + t
            # seen_sids 包含当前已买过的全部历史（用于召回与评测去重，不含 target_sid）
            seen_sids = list(dict.fromkeys(prefix + window[:idx]))
            turns.append(
                {
                    "turn": t + 1,
                    "recent_sids": window[idx - recent_window : idx],
                    "full_hist_sids": seen_sids,
                    "target_sid": window[idx],
                    "seen_sids": seen_sids,
                }
            )
        episodes.append({"user_id": uid, "turns": turns})
    return episodes


def summarize_split_lengths(csv_path: Path, dedup_adjacent: bool = True) -> dict[str, float | int]:
    """统计单个 split 中每个用户最长交互序列的长度分布，用于论文数据表与长序列切分参考。"""
    df = pd.read_csv(csv_path)
    user_longest: dict[str, int] = {}
    for _, row in df.iterrows():
        uid = str(row["user_id"])
        hist_sids = _parse_list_cell(row["history_item_sid"])
        seq = list(hist_sids) + [str(row["item_sid"]).strip()]
        if dedup_adjacent:
            seq = _dedup_adjacent(seq)
        user_longest[uid] = max(user_longest.get(uid, 0), len(seq))

    lengths = sorted(user_longest.values())
    if not lengths:
        return {"total_users": 0, "min_len": 0, "median_len": 0, "p90_len": 0, "max_len": 0, "ge_6": 0, "ge_8": 0, "ge_10": 0}
    n = len(lengths)
    return {
        "total_users": n,
        "min_len": lengths[0],
        "median_len": lengths[n // 2],
        "p90_len": lengths[min(n - 1, int(n * 0.9))],
        "max_len": lengths[-1],
        "ge_6": sum(1 for L in lengths if L >= 6),
        "ge_8": sum(1 for L in lengths if L >= 8),
        "ge_10": sum(1 for L in lengths if L >= 10),
    }


def build_all(
    minirec_dir: Path,
    category: str,
    out_dir: Path,
    init_hist_len: int = 2,
    num_turns: int = 4,
    recent_window: int = 2,
    dedup_adjacent: bool = True,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    sid2meta, valid_sids = load_sid_metadata(minirec_dir, category)
    (out_dir / "sid2meta.json").write_text(
        json.dumps(sid2meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "valid_sids.json").write_text(
        json.dumps(valid_sids, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    amazon_dir = minirec_dir / "data" / "Amazon"
    counts = {}
    length_stats = {}
    for split in ("train", "valid", "test"):
        csv_files = sorted((amazon_dir / split).glob(f"{category}*.csv"))
        if not csv_files:
            continue
        length_stats[split] = summarize_split_lengths(csv_files[0], dedup_adjacent=dedup_adjacent)
        eps = extract_episodes_from_csv(
            csv_files[0],
            init_hist_len=init_hist_len,
            num_turns=num_turns,
            recent_window=recent_window,
            dedup_adjacent=dedup_adjacent,
        )
        out_path = out_dir / f"{split}_episodes.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for ep in eps:
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")
        counts[split] = len(eps)

    stats_payload = {
        "category": category,
        "num_items_sid2meta": len(sid2meta),
        "num_valid_sids": len(valid_sids),
        "init_hist_len": init_hist_len,
        "num_turns": num_turns,
        "recent_window": recent_window,
        "dedup_adjacent": dedup_adjacent,
        "episode_counts": counts,
        "user_sequence_length_stats": length_stats,
    }
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(stats_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"[{category} | T={num_turns}] sid2meta={len(sid2meta)}, valid_sids={len(valid_sids)}, "
        f"episodes={counts}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minirec_dir", type=str, default="../MiniOneRec-main")
    parser.add_argument("--category", type=str, default="Industrial_and_Scientific")
    parser.add_argument("--out_dir", type=str, default="outputs/industrial")
    parser.add_argument("--init_hist_len", type=int, default=2)
    parser.add_argument("--num_turns", type=int, default=4)
    parser.add_argument("--recent_window", type=int, default=2)
    parser.add_argument("--keep_adjacent_dup", action="store_true")
    args = parser.parse_args()

    build_all(
        minirec_dir=Path(args.minirec_dir),
        category=args.category,
        out_dir=Path(args.out_dir),
        init_hist_len=args.init_hist_len,
        num_turns=args.num_turns,
        recent_window=args.recent_window,
        dedup_adjacent=not args.keep_adjacent_dup,
    )
