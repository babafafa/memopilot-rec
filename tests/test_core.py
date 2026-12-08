import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from data.build_episodes import (
    extract_episodes_from_csv,
    load_sid_metadata,
    summarize_split_lengths,
)
from env.memory_template import build_memory_messages
from env.metrics_and_parser import (
    compute_discounted_returns_and_advantages,
    compute_ranking_metrics,
    extract_strategy_prompt,
    has_verified_knowledge,
)
from env.rerank_player import (
    FrozenRerankPlayer,
    build_full_history_guidance,
    build_rerank_messages,
    build_shuffled_recall_tiers,
    format_recall_tier,
    parse_ranked_indices,
    rrf_fuse_rankings,
    shuffle_candidates_deterministically,
)
from eval.eval_recpilot import eval_retriever_only, eval_static_rerank, summarize_active_diag
from retriever.prefix_trie import ConstrainedLogitsProcessor, SIDPrefixTrie, get_hash


def test_extract_episodes_dedup_turns_and_length_stats(tmp_path: Path):
    csv_path = tmp_path / "sample.csv"
    # raw sequence: A -> A -> B -> C -> D -> E -> F (after adjacent dedup: A, B, C, D, E, F; len=6)
    csv_path.write_text(
        "user_id,history_item_title,item_title,history_item_id,item_id,history_item_sid,item_sid\n"
        "u1,\"['Item A', 'Item A', 'Item B', 'Item C', 'Item D', 'Item E']\",\"Item F\","
        "\"['idA', 'idA', 'idB', 'idC', 'idD', 'idE']\",\"idF\","
        "\"['<a_1><b_1><c_1>', '<a_1><b_1><c_1>', '<a_2><b_2><c_2>', '<a_3><b_3><c_3>', '<a_4><b_4><c_4>', '<a_5><b_5><c_5>']\","
        "\"<a_6><b_6><c_6>\"\n"
        # Short user: only 3 unique items -> skipped for min_len=6
        "u2,\"['Item A', 'Item B']\",\"Item C\",\"['idA', 'idB']\",\"idC\","
        "\"['<a_1><b_1><c_1>', '<a_2><b_2><c_2>']\",\"<a_3><b_3><c_3>\"\n",
        encoding="utf-8",
    )

    stats = summarize_split_lengths(csv_path, dedup_adjacent=True)
    assert stats["total_users"] == 2
    assert stats["min_len"] == 3
    assert stats["max_len"] == 6
    assert stats["ge_6"] == 1
    assert stats["ge_8"] == 0

    episodes = extract_episodes_from_csv(
        csv_path,
        init_hist_len=2,
        num_turns=4,
        recent_window=2,
        dedup_adjacent=True,
    )
    assert len(episodes) == 1
    ep = episodes[0]
    assert ep["user_id"] == "u1"
    assert len(ep["turns"]) == 4

    t0, t1, _, t3 = ep["turns"]
    assert t0["turn"] == 1
    assert t0["target_sid"] == "<a_3><b_3><c_3>"
    assert t0["recent_sids"] == ["<a_1><b_1><c_1>", "<a_2><b_2><c_2>"]
    assert t1["target_sid"] == "<a_4><b_4><c_4>"
    assert t1["recent_sids"] == ["<a_2><b_2><c_2>", "<a_3><b_3><c_3>"]
    assert t3["target_sid"] == "<a_6><b_6><c_6>"
    assert t3["full_hist_sids"] == [
        "<a_1><b_1><c_1>",
        "<a_2><b_2><c_2>",
        "<a_3><b_3><c_3>",
        "<a_4><b_4><c_4>",
        "<a_5><b_5><c_5>",
    ]


@pytest.mark.parametrize("category", ["Industrial_and_Scientific", "Office_Products"])
def test_load_sid_metadata_from_minirec(category: str):
    minirec_dir = Path(__file__).resolve().parents[2] / "MiniOneRec-main"
    if not minirec_dir.exists():
        pytest.skip("MiniOneRec-main sibling directory not present")

    sid2meta, valid_sids = load_sid_metadata(minirec_dir, category)
    assert len(valid_sids) > 1000
    assert len(valid_sids) == len(set(valid_sids))
    sample = valid_sids[0]
    assert sample in sid2meta
    assert "title" in sid2meta[sample]


class _FakeTokenizer:
    eos_token_id = 999

    def __init__(self):
        self._vocab = {
            "<a_1>": 10,
            "<a_2>": 11,
            "<b_1>": 20,
            "<c_1>": 30,
            "<c_2>": 31,
        }

    def __call__(self, text: str):
        import re

        assert text.startswith("### Response:\n")
        rest = text[len("### Response:\n") :].strip()
        ids = [1, 2, 3]
        for tok in re.findall(r"<[a-c]_\d+>", rest):
            ids.append(self._vocab[tok])
        ids.append(3)  # trailing newline token
        return SimpleNamespace(input_ids=ids)


def test_sid_prefix_trie_and_logits_processor():
    valid = ["<a_1><b_1><c_1>", "<a_1><b_1><c_2>", "<a_2><b_1><c_1>"]
    trie = SIDPrefixTrie(valid)
    assert trie.is_valid("<a_1><b_1><c_1>")
    assert not trie.is_valid("<a_2><b_1><c_2>")
    assert trie.allowed_next_tokens(["<a_1>", "<b_1>"]) == ["<c_1>", "<c_2>"]

    tok = _FakeTokenizer()
    hash_dict, prefix_idx = trie.build_response_hash_dict(tok, model_name="qwen2.5")
    assert prefix_idx == 3

    def prefix_allowed_fn(batch_id, hash_key):
        return hash_dict.get(get_hash(hash_key), [tok.eos_token_id])

    proc = ConstrainedLogitsProcessor(
        prefix_allowed_tokens_fn=prefix_allowed_fn,
        num_beams=1,
        prefix_index=prefix_idx,
        eos_token_id=tok.eos_token_id,
    )

    scores = torch.zeros((1, 1000), dtype=torch.float32)
    masked0 = proc(torch.tensor([[100, 1, 2, 3]], dtype=torch.long), scores)
    assert math.isfinite(masked0[0, 10].item())
    assert math.isfinite(masked0[0, 11].item())
    assert math.isinf(masked0[0, 20].item()) and masked0[0, 20].item() < 0

    masked1 = proc(torch.tensor([[100, 1, 2, 3, 10]], dtype=torch.long), scores)
    assert math.isfinite(masked1[0, 20].item())
    assert math.isinf(masked1[0, 30].item())

    masked2 = proc(torch.tensor([[100, 1, 2, 3, 10, 20]], dtype=torch.long), scores)
    assert math.isfinite(masked2[0, 30].item())
    assert math.isfinite(masked2[0, 31].item())
    assert math.isinf(masked2[0, 999].item())


def test_extract_strategy_prompt_validation():
    good = (
        "<cheatsheet>\n"
        "<knowledge_base>Tier 1: prefers precision tools</knowledge_base>\n"
        "<final_strategy_prompt>Prioritize high-precision calipers and avoid cheap plastic kits.</final_strategy_prompt>\n"
        "</cheatsheet>"
    )
    guidance, valid = extract_strategy_prompt(good, max_chars=500)
    assert valid is True
    assert "precision calipers" in guidance

    none_msg = "<cheatsheet><final_strategy_prompt>None</final_strategy_prompt></cheatsheet>"
    guidance_none, valid_none = extract_strategy_prompt(none_msg)
    assert valid_none is True
    assert guidance_none == "None"

    missing_cheatsheet = "<final_strategy_prompt>Only strategy</final_strategy_prompt>"
    _, valid_missing = extract_strategy_prompt(missing_cheatsheet)
    assert valid_missing is False

    sid_leak = "<cheatsheet><final_strategy_prompt>Pick <a_12><b_4><c_9></final_strategy_prompt></cheatsheet>"
    _, valid_leak = extract_strategy_prompt(sid_leak)
    assert valid_leak is False

    too_long = f"<cheatsheet><final_strategy_prompt>{'x' * 501}</final_strategy_prompt></cheatsheet>"
    _, valid_len = extract_strategy_prompt(too_long, max_chars=500)
    assert valid_len is False

    kb_unverified = (
        "<cheatsheet><knowledge_base><item id='1'><pattern>p</pattern>"
        "<status>Hypothesis</status><evidence>Ref: T1. Obs: 1, Succ: 0</evidence></item></knowledge_base>"
        "<final_strategy_prompt>Boost Acme</final_strategy_prompt></cheatsheet>"
    )
    assert has_verified_knowledge(kb_unverified) is False

    kb_placeholder = (
        "<cheatsheet><knowledge_base><status>Hypothesis|Verified|Confirmed</status></knowledge_base>"
        "<final_strategy_prompt>Boost Acme</final_strategy_prompt></cheatsheet>"
    )
    assert has_verified_knowledge(kb_placeholder) is False

    kb_verified = (
        "<cheatsheet><knowledge_base><item id='1'><pattern>p</pattern>"
        "<status>Verified</status><evidence>Ref: T1,T2. Obs: 2, Succ: 1</evidence></item></knowledge_base>"
        "<final_strategy_prompt>Boost Acme</final_strategy_prompt></cheatsheet>"
    )
    assert has_verified_knowledge(kb_verified) is True


def test_compute_ranking_metrics_and_advantages():
    cands = ["s1", "s2", "s3", "s4"]
    m1 = compute_ranking_metrics(cands, "s1", k=10)
    assert m1["hit@k"] == 1.0
    assert m1["ndcg@k"] == pytest.approx(1.0)
    assert m1["mrr@k"] == pytest.approx(1.0)
    assert m1["hit_rank"] == 1

    m3 = compute_ranking_metrics(cands, "s3", k=10)
    assert m3["hit@k"] == 1.0
    assert m3["ndcg@k"] == pytest.approx(1.0 / math.log2(4.0))
    assert m3["mrr@k"] == pytest.approx(1.0 / 3.0)

    mmiss = compute_ranking_metrics(["s1", "s1", "s2"], "s9", k=10)
    assert mmiss["hit@k"] == 0.0
    assert mmiss["uniq_count"] == 2

    turn_records = [
        [
            [
                {"prompt_ids": [1], "completion_ids": [2], "reward": 1.0},
                {"prompt_ids": [1], "completion_ids": [3], "reward": 0.0},
            ],
            [
                {"prompt_ids": [4], "completion_ids": [5], "reward": 0.5},
                {"prompt_ids": [4], "completion_ids": [6], "reward": 0.5},
            ],
        ],
        [
            [
                {"prompt_ids": [7], "completion_ids": [8], "reward": 0.8},
                {"prompt_ids": [7], "completion_ids": [9], "reward": 0.2},
            ],
            [
                {"prompt_ids": [10], "completion_ids": [11], "reward": 0.0},
                {"prompt_ids": [10], "completion_ids": [12], "reward": 0.0},
            ],
        ],
    ]
    samples_proxy, active_groups, returns_proxy = compute_discounted_returns_and_advantages(
        turn_records, gamma=0.0, norm_std=False
    )
    assert active_groups == 2
    assert len(samples_proxy) == 4
    assert samples_proxy[0]["adv"] == pytest.approx(0.5)
    assert samples_proxy[1]["adv"] == pytest.approx(-0.5)
    assert len(returns_proxy) == 8

    samples_disc, _, _ = compute_discounted_returns_and_advantages(
        turn_records, gamma=0.5, norm_std=False
    )
    assert samples_disc[0]["adv"] == pytest.approx(0.65)
    assert samples_disc[1]["adv"] == pytest.approx(-0.65)


def test_recall_prior_tiers_and_pool_size_and_eval_helpers(monkeypatch):
    assert format_recall_tier(1) == "High"
    assert format_recall_tier(5) == "High"
    assert format_recall_tier(6) == "Medium"
    assert format_recall_tier(15) == "Medium"
    assert format_recall_tier(16) == "Exploratory"

    sid2meta = {
        f"s{i}": {"title": f"Tool {i}", "categories": "Lab > Precision", "brand": "Acme"}
        for i in range(1, 21)
    }
    cands = [f"s{i}" for i in range(1, 21)]

    shuf_a, fb_a = shuffle_candidates_deterministically(cands, "user_42", 0)
    tiers_a = build_shuffled_recall_tiers(fb_a)
    assert len(tiers_a) == 20
    assert tiers_a.count("High") == 5
    assert tiers_a.count("Medium") == 10
    assert tiers_a.count("Exploratory") == 5
    # Top-1 original item `s1` must receive `High` tier after shuffling
    s1_shuf_idx = shuf_a.index("s1")
    assert tiers_a[s1_shuf_idx] == "High"
    s20_shuf_idx = shuf_a.index("s20")
    assert tiers_a[s20_shuf_idx] == "Exploratory"

    msgs_prior = build_rerank_messages(
        ["s1", "s2"], shuf_a, "Prefer Acme precision tools.", sid2meta, recall_tiers=tiers_a
    )
    assert "[CF-Prior: High]" in msgs_prior[1]["content"]
    assert "CF-Prior" in msgs_prior[0]["content"]

    msgs_blind = build_rerank_messages(
        ["s1", "s2"], shuf_a, "Prefer Acme precision tools.", sid2meta, recall_tiers=None
    )
    assert "[CF-Prior:" not in msgs_blind[1]["content"]

    parsed = parse_ranked_indices("[3, 1, 3, 99, 2]", num_candidates=20, top_k=5, fallback_order=fb_a)
    assert len(parsed) == 5
    assert parsed[:3] == [3, 1, 2]
    assert len(set(parsed)) == 5

    # Uncapped full history vs capped
    full_uncapped = build_full_history_guidance([f"s{i}" for i in range(1, 11)], sid2meta)
    assert "Tool 1 " in full_uncapped and "Tool 10" in full_uncapped
    full_capped = build_full_history_guidance([f"s{i}" for i in range(1, 11)], sid2meta, max_items=2)
    assert "Tool 1 " not in full_capped and "Tool 9" in full_capped and "Tool 10" in full_capped

    mem_msgs = build_memory_messages(
        prev_memory="<cheatsheet>old</cheatsheet>",
        turn_idx=1,
        recent_sids=["s1", "s2"],
        actual_sid="s3",
        sid2meta=sid2meta,
        prev_top5_sids=["s4", "s3"],
        prev_ndcg=0.63,
        prev_hit_rank=2,
    )
    assert "Turn 1" in mem_msgs[1]["content"]
    assert "rank=2" in mem_msgs[1]["content"]

    captured_payloads = []

    def _fake_post(url, json=None, timeout=30):
        captured_payloads.append(json)
        resp = MagicMock()
        resp.json.return_value = {"choices": [{"message": {"content": "[2, 1]"}}]}
        resp.raise_for_status.return_value = None
        return resp

    monkeypatch.setattr("env.rerank_player.requests.post", _fake_post)

    # Test pool truncation (rerank_pool_size=8 out of 20) + tiered prior + llm_only vs rrf
    player = FrozenRerankPlayer(
        "Qwen/Qwen2.5-3B-Instruct",
        backend="vllm",
        vllm_url="http://mock",
        recall_prior="tiered",
        rerank_pool_size=8,
        fusion_mode="llm_only",
    )
    shuf_8, _ = shuffle_candidates_deterministically(cands[:8], "user_42", 0)
    out = player.rerank_batch(
        [
            {
                "user_id": "user_42",
                "turn_idx": 0,
                "recent_sids": ["s1", "s2"],
                "candidates": cands,
                "guidance": "Focus on Acme",
            }
        ],
        sid2meta=sid2meta,
        top_k=5,
    )
    assert len(out) == 1
    assert out[0][:2] == [shuf_8[1], shuf_8[0]]
    assert all(item in cands[:8] for item in out[0])
    assert "[Candidate Products (1 to 8)]:" in captured_payloads[-1]["messages"][1]["content"]
    assert "[CF-Prior: High]" in captured_payloads[-1]["messages"][1]["content"]

    # Test RRF rescues mid-tail LLM #1 pick (e.g. s18) into Top-10 while keeping s1 near the top
    llm_order = ["s18"] + [s for s in cands if s != "s18"]
    fused = rrf_fuse_rankings(cands, llm_order, top_k=10, llm_weight=0.85, rrf_k0=10.0)
    assert "s1" in fused[:2]
    assert "s18" in fused[:10]

    # Test eval_retriever_only & eval_static_rerank unified AvgLen tracking
    sample_eps = [
        {
            "user_id": "user_42",
            "turns": [
                {
                    "turn": 1,
                    "recent_sids": ["s1", "s2"],
                    "full_hist_sids": ["s1", "s2"],
                    "target_sid": "s3",
                    "candidates": cands,
                },
                {
                    "turn": 2,
                    "recent_sids": ["s2", "s3"],
                    "full_hist_sids": ["s1", "s2", "s3"],
                    "target_sid": "s4",
                    "candidates": cands,
                },
            ],
        }
    ]
    ret_row = eval_retriever_only(sample_eps)
    assert ret_row["hit"] == 1.0  # s4 is rank 4 in cands

    nm_row, _ = eval_static_rerank("No Memory", player, sample_eps, sid2meta, use_full_history=False)
    fh_row, _ = eval_static_rerank("Full History", player, sample_eps, sid2meta, use_full_history=True)
    assert nm_row["avg_len"] == 0.0
    assert nm_row["none_rate"] == 1.0
    assert fh_row["avg_len"] > 50.0
    assert fh_row["none_rate"] == 0.0

    diag_summary = summarize_active_diag(
        {
            "name": "RecPilot",
            "nm": [{"ndcg@k": 0.2, "hit@k": 0.0}],
            "gd": [{"ndcg@k": 0.7, "hit@k": 1.0}],
        }
    )
    assert diag_summary["active_count"] == 1
    assert diag_summary["delta_ndcg"] == pytest.approx(0.5)
