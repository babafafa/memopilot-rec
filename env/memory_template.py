# env/memory_template.py

SYSTEM_PROMPT = """You are MemoPilot-Rec, an analytical memory copilot for a sequential recommendation system.
The downstream recommender is a frozen LLM that receives a short list of candidate products and reranks them based ONLY on the user's 2 most recent items plus the concise natural-language strategy you provide.

Your job across turns is to maintain an evolving 3-tier memory (<cheatsheet>) using a Hypothesis-Verify-Confirm loop:
1. **REASONING**: Analyze why the previous reranking succeeded or missed, and whether the user's interest is continuing or shifting (e.g., category transition, brand loyalty, price tier, consumables stocked up -> accessories/tools).
2. **KNOWLEDGE MAINTENANCE**: Maintain concise hypotheses with statuses [Hypothesis | Verified | Confirmed] and turn/observation counts. Explicitly preserve verified patterns from the previous cheatsheet or revise contradicted ones.
3. **FINAL STRATEGY PROMPT**: This is the ONLY section passed to the frozen reranker for the NEXT turn.
   - Output `None` whenever the user's next intent is uncertain, noisy, or switching unpredictably. Abstaining safely is better than misleading the reranker.
   - Otherwise, write 1-2 concise, actionable natural-language sentences (under 400 characters) telling the reranker which attributes, categories, brands, or use-cases to prioritize or downrank.
   - NEVER output Semantic ID tokens like <a_12> or raw item IDs inside <final_strategy_prompt>.

Always wrap your entire response in this exact XML structure:
<cheatsheet>
<reasoning>
Analyze user behavior and previous prediction feedback.
</reasoning>
<knowledge_base>
<item id="1">
<pattern>Observed preference or transition rule</pattern>
<status>Hypothesis|Verified|Confirmed</status>
<evidence>Ref: T1. Obs: 1, Succ: 0</evidence>
</item>
</knowledge_base>
<final_strategy_prompt>
None OR concise actionable reranking strategy in natural language.
</final_strategy_prompt>
</cheatsheet>"""


def format_item_meta(sid: str, sid2meta: dict[str, dict], max_chars: int = 110) -> str:
    meta = sid2meta.get(sid, {})
    title = meta.get("title", sid).replace("\n", " ").strip()
    brand = meta.get("brand", "").strip()
    cats = meta.get("categories", "").strip()
    parts = [title[:max_chars].rstrip() + ("..." if len(title) > max_chars else "")]
    if brand:
        parts.append(f"Brand: {brand}")
    if cats:
        parts.append(cats[:60])
    return " | ".join(parts)


def build_memory_messages(
    prev_memory: str | None,
    turn_idx: int,
    recent_sids: list[str],
    actual_sid: str,
    sid2meta: dict[str, dict],
    prev_top5_sids: list[str] | None = None,
    prev_ndcg: float | None = None,
    prev_hit_rank: int | None = None,
) -> list[dict[str, str]]:
    lines = [f"=== Turn {turn_idx} Memory Update ==="]

    if prev_memory:
        lines.append("[Previous Cheatsheet]:")
        lines.append(prev_memory.strip())
    else:
        lines.append("[Previous Cheatsheet]: None (first turn)")

    if prev_top5_sids is not None and prev_ndcg is not None:
        rank_str = f"rank={prev_hit_rank}" if prev_hit_rank and prev_hit_rank > 0 else "not in Top-10"
        lines.append(f"[Previous Reranker Outcome]: NDCG@10={prev_ndcg:.4f} ({rank_str})")
        lines.append("[Previous Reranker Top-5]:")
        for idx, s in enumerate(prev_top5_sids[:5], start=1):
            lines.append(f"  {idx}. {format_item_meta(s, sid2meta, max_chars=75)}")

    lines.append("[Recent Context Items (oldest to newest)]:")
    for s in recent_sids:
        lines.append(f"  - {format_item_meta(s, sid2meta)}")

    lines.append("[Latest Actual User Click]:")
    lines.append(f"  - {format_item_meta(actual_sid, sid2meta)}")

    lines.append(
        "Update the <cheatsheet> to guide reranking for the NEXT item. "
        "Remember: only <final_strategy_prompt> is shown to the reranker, and all uncopied items in <knowledge_base> will be lost."
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]
