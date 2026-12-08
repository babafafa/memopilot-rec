# retriever/cache_candidates.py
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "OFF")

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessorList

from retriever.prefix_trie import ConstrainedLogitsProcessor, SID_RE, SIDPrefixTrie, get_hash


def format_minirec_eval_prompt(recent_sids: list[str]) -> str:
    """与 MiniOneRec EvalSidDataset 完全一致的输入提示格式。"""
    history = ", ".join(recent_sids)
    return (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request. \n\n"
        "### Instruction:\n"
        "Can you predict the next possible item the user may expect?\n\n"
        "### User Input: \n"
        f"Can you predict the next possible item the user may expect, given the following chronological interaction history: {history}\n\n"
        "### Response:\n"
    )


def _extract_sid(text: str) -> str | None:
    m = SID_RE.search(text or "")
    return m.group(0) if m else None


@torch.no_grad()
def retrieve_batch(
    model,
    tokenizer,
    prompts: list[str],
    hash_dict: dict[str, list[int]],
    prefix_index: int,
    model_name: str,
    num_beams: int = 35,
    max_new_tokens: int = 16,
) -> list[list[str]]:
    device = next(model.parameters()).device
    encoded = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    max_len = max(len(x) for x in encoded)
    pad_id = tokenizer.pad_token_id
    input_ids = [[pad_id] * (max_len - len(x)) + x for x in encoded]
    attn_mask = [[0] * (max_len - len(x)) + [1] * len(x) for x in encoded]

    def prefix_allowed_tokens_fn(batch_id: int, key_ids: list[int]) -> list[int]:
        del batch_id
        return hash_dict.get(get_hash(key_ids), [])

    gen_cfg = GenerationConfig(
        num_beams=num_beams,
        num_return_sequences=num_beams,
        length_penalty=0.0,
        pad_token_id=pad_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        top_k=None,
        top_p=None,
    )
    clp = ConstrainedLogitsProcessor(
        prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
        num_beams=num_beams,
        prefix_index=prefix_index,
        eos_token_id=tokenizer.eos_token_id,
    )
    out = model.generate(
        torch.tensor(input_ids, dtype=torch.long, device=device),
        attention_mask=torch.tensor(attn_mask, dtype=torch.long, device=device),
        generation_config=gen_cfg,
        do_sample=False,
        top_k=None,
        top_p=None,
        logits_processor=LogitsProcessorList([clp]),
    )
    completions = out[:, max_len:]
    if "llama" in model_name.lower():
        decoded = tokenizer.batch_decode(
            completions, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
    else:
        decoded = tokenizer.batch_decode(completions, skip_special_tokens=True)

    grouped: list[list[str]] = []
    for i in range(len(prompts)):
        beams = decoded[i * num_beams : (i + 1) * num_beams]
        cands = []
        seen = set()
        for b in beams:
            sid = _extract_sid(b.split("Response:\n")[-1].strip())
            if sid and sid not in seen:
                seen.add(sid)
                cands.append(sid)
        grouped.append(cands)
    return grouped


def cache_split(
    model,
    tokenizer,
    in_path: Path,
    out_path: Path,
    hash_dict: dict[str, list[int]],
    prefix_index: int,
    valid_sids_set: set[str],
    model_name: str,
    batch_size: int = 8,
    num_beams: int = 35,
    top_k: int = 30,
    max_episodes: int = -1,
):
    episodes = [json.loads(line) for line in in_path.open("r", encoding="utf-8")]
    if max_episodes > 0:
        episodes = episodes[:max_episodes]

    flat_refs: list[tuple[int, int, str, set[str]]] = []
    for ep_idx, ep in enumerate(episodes):
        for t_idx, turn in enumerate(ep["turns"]):
            prompt = format_minirec_eval_prompt(turn["recent_sids"])
            seen_set = set(turn.get("seen_sids") or turn["recent_sids"])
            flat_refs.append((ep_idx, t_idx, prompt, seen_set))

    recall10 = 0
    recall_k = 0
    total_eval = 0

    for start in tqdm(range(0, len(flat_refs), batch_size), desc=f"Caching {in_path.name}"):
        chunk = flat_refs[start : start + batch_size]
        prompts = [x[2] for x in chunk]
        batch_cands = retrieve_batch(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            hash_dict=hash_dict,
            prefix_index=prefix_index,
            model_name=model_name,
            num_beams=num_beams,
        )
        for (ep_idx, t_idx, _, seen_set), raw_cands in zip(chunk, batch_cands):
            filtered = [
                s for s in raw_cands if s in valid_sids_set and s not in seen_set
            ][:top_k]
            turn = episodes[ep_idx]["turns"][t_idx]
            turn["candidates"] = filtered
            if t_idx >= 1:  # Turns 2..T 对齐评测口径
                tgt = turn["target_sid"]
                total_eval += 1
                if tgt in filtered[:10]:
                    recall10 += 1
                if tgt in filtered:
                    recall_k += 1

    with out_path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    if total_eval > 0:
        print(
            f"[{in_path.name}] Saved {len(episodes)} eps to {out_path} | "
            f"Retriever Recall@10={recall10 / total_eval:.4f} | Recall@{top_k}={recall_k / total_eval:.4f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, default="../MiniOneRec-main/ckpt/Industrial_ckpt")
    parser.add_argument("--data_dir", type=str, default="outputs/industrial")
    parser.add_argument("--splits", type=str, nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_beams", type=int, default=35)
    parser.add_argument("--top_k", type=int, default=30)
    parser.add_argument("--max_episodes", type=int, default=-1)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    valid_sids = json.loads((data_dir / "valid_sids.json").read_text(encoding="utf-8"))
    trie = SIDPrefixTrie(valid_sids)

    tokenizer = AutoTokenizer.from_pretrained(args.ckpt_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    hash_dict, prefix_index = trie.build_response_hash_dict(tokenizer, model_name=args.ckpt_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_kwargs = {
        "dtype": torch.bfloat16 if device.type == "cuda" else torch.float32,
        "trust_remote_code": True,
    }
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["low_cpu_mem_usage"] = False

    model = AutoModelForCausalLM.from_pretrained(args.ckpt_path, **load_kwargs)
    if "device_map" not in load_kwargs:
        model = model.to(device)
    model.eval()
    model.config.pad_token_id = tokenizer.eos_token_id
    model.config.eos_token_id = tokenizer.eos_token_id

    for split in args.splits:
        in_path = data_dir / f"{split}_episodes.jsonl"
        if not in_path.exists():
            continue
        out_path = data_dir / f"{split}_episodes_cands.jsonl"
        cache_split(
            model=model,
            tokenizer=tokenizer,
            in_path=in_path,
            out_path=out_path,
            hash_dict=hash_dict,
            prefix_index=prefix_index,
            valid_sids_set=trie.valid_sids,
            model_name=args.ckpt_path,
            batch_size=args.batch_size,
            num_beams=args.num_beams,
            top_k=args.top_k,
            max_episodes=args.max_episodes,
        )


if __name__ == "__main__":
    main()
