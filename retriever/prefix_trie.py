# retriever/prefix_trie.py
from collections import defaultdict
import re
from typing import Callable, Sequence
import warnings

import torch

try:
    from transformers.generation import LogitsProcessor as _HFLogitsProcessor
except ImportError:  # pragma: no cover - allows pure unit testing without transformers
    _HFLogitsProcessor = object

SID_RE = re.compile(r"<a_\d+><b_\d+><c_\d+>")
SID_TOKEN_RE = re.compile(r"<[a-c]_\d+>")


def get_hash(token_ids: Sequence[int]) -> str:
    return "-".join(str(int(x)) for x in token_ids)


class SIDPrefixTrie:
    """基于全库合法 3 层 SID 构建前缀树（兼容 MiniOneRec 约束解码）。"""

    def __init__(self, valid_sids: Sequence[str]):
        self.valid_sids_list: list[str] = []
        self.valid_sids: set[str] = set()
        self.children: dict[tuple[str, ...], set[str]] = defaultdict(set)

        for sid in valid_sids:
            tokens = tuple(SID_TOKEN_RE.findall(sid))
            if len(tokens) != 3 or "".join(tokens) != sid:
                continue
            if sid not in self.valid_sids:
                self.valid_sids.add(sid)
                self.valid_sids_list.append(sid)
            for i in range(len(tokens)):
                self.children[tokens[:i]].add(tokens[i])

        self._sorted_children = {k: sorted(v) for k, v in self.children.items()}

    def is_valid(self, sid: str | None) -> bool:
        return bool(sid) and sid in self.valid_sids

    def allowed_next_tokens(self, prefix_tokens: Sequence[str]) -> list[str]:
        return self._sorted_children.get(tuple(prefix_tokens), [])

    def build_response_hash_dict(
        self,
        tokenizer,
        model_name: str = "",
    ) -> tuple[dict[str, list[int]], int]:
        """
        完全对齐 MiniOneRec evaluate.py 的前缀树构建方式：
        对每条合法 SID 构造 '### Response:\\n{sid}\\n' + eos 构建 hash_dict。
        """
        lower_name = (model_name or "").lower()
        is_llama = "llama" in lower_name
        prefix_index = 4 if "gpt2" in lower_name else 3
        eos_id = tokenizer.eos_token_id

        hash_sets: dict[str, set[int]] = defaultdict(set)
        for sid in self.valid_sids_list:
            text = f"### Response:\n{sid}\n"
            ids = list(tokenizer(text).input_ids)
            if is_llama:
                ids = ids[1:]
            if eos_id is not None:
                ids.append(eos_id)
            for i in range(prefix_index, len(ids)):
                key = get_hash(ids[:i]) if i == prefix_index else get_hash(ids[prefix_index:i])
                hash_sets[key].add(int(ids[i]))

        return {k: sorted(v) for k, v in hash_sets.items()}, prefix_index


class ConstrainedLogitsProcessor(_HFLogitsProcessor):
    """对齐 MiniOneRec LogitProcessor.py 的批量束搜索前缀树掩码处理器。"""

    def __init__(
        self,
        prefix_allowed_tokens_fn: Callable[[int, list[int]], list[int]],
        num_beams: int,
        prefix_index: int = 3,
        eos_token_id: int | None = None,
    ):
        self._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        self._num_beams = num_beams
        self.prefix_index = prefix_index
        self.eos_token_id = eos_token_id
        self.count = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        scores = torch.nn.functional.log_softmax(scores, dim=-1)
        mask = torch.full_like(scores, float("-inf"))

        for batch_id, beam_sent in enumerate(
            input_ids.view(-1, self._num_beams, input_ids.shape[-1])
        ):
            for beam_id, sent in enumerate(beam_sent):
                tail = sent[-self.prefix_index :] if self.count == 0 else sent[-self.count :]
                hash_key = [int(x) for x in tail.tolist()]
                allowed = self._prefix_allowed_tokens_fn(batch_id, hash_key)
                row_idx = batch_id * self._num_beams + beam_id
                if not allowed:
                    warnings.warn(f"No valid tokens for hash_key={hash_key} at step={self.count}")
                    if self.eos_token_id is not None:
                        mask[row_idx, self.eos_token_id] = 0.0
                    continue
                mask[row_idx, allowed] = 0.0

        self.count += 1
        return scores + mask
