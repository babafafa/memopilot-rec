# env/copilot_utils.py
import torch


@torch.no_grad()
def generate_copilot_chunks(
    model,
    tokenizer,
    prompts_text: list[str],
    gen_batch_size: int = 16,
    max_prompt_len: int = 1536,
    max_new_tokens: int = 420,
    do_sample: bool = True,
    temperature: float = 0.85,
    top_p: float = 0.95,
) -> list[tuple[list[int], list[int], str]]:
    """分块生成 Copilot 的 3-Tier <cheatsheet>，返回 (prompt_ids, completion_ids, text)。"""
    results: list[tuple[list[int], list[int], str]] = []
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device

    for start in range(0, len(prompts_text), gen_batch_size):
        chunk = prompts_text[start : start + gen_batch_size]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_len,
        ).to(device)

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "use_cache": True,
            "pad_token_id": pad_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        else:
            gen_kwargs["top_k"] = None
            gen_kwargs["top_p"] = None

        gen_out = model.generate(**enc, **gen_kwargs)
        input_width = enc["input_ids"].shape[1]
        attn_mask = enc["attention_mask"]

        for i in range(len(chunk)):
            p_len = int(attn_mask[i].sum().item())
            p_ids = enc["input_ids"][i, input_width - p_len :].tolist()

            c_tensor = gen_out[i, input_width:]
            eos_pos = (c_tensor == eos_id).nonzero(as_tuple=True)[0]
            if len(eos_pos) > 0:
                c_tensor = c_tensor[: int(eos_pos[0].item()) + 1]
            c_ids = c_tensor.tolist() or [eos_id]
            mem_text = tokenizer.decode(c_ids, skip_special_tokens=True)
            results.append((p_ids, c_ids, mem_text))

    return results
