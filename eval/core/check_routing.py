"""
Stage 1 - Does the router send each question to the right Act?

    python -m eval.core.check_routing          # keyword routing (real chat_node, no LLM calls)
    python -m eval.core.check_routing --llm    # + intent / follow-up via the real router_node (small model)
    python -m eval.core.check_routing --strict # exit 1 if any case filters out the right Act

Runs the shipped chat_node with a stand-in dispatcher (no tool call), so it measures
exactly the keyword routing in src/agent.py with zero LLM cost (routing is deterministic:
no strong keyword -> every Act is searched). Follow-ups are skipped: their routing
depends on the conversation, which run_core replays. Reported per legal case:
  filter        the Acts retrieval will be restricted to; "global" (no strong keyword, or > 2 Acts)
  filter_ok     global, or the filter contains an expected Act
  harmful       the filter EXCLUDES every expected Act (the right statute is filtered out)
  metamorphic   lowercase / typo / Hinglish variants get the same filter
"""
from __future__ import annotations

import argparse
import json

from langchain_core.messages import AIMessage, HumanMessage

from eval.common import goldens as G
from eval.common.paths import RESULTS
from eval.common.variants import VARIANTS


class _NoToolBig:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return AIMessage(content="")


class _GeneralSmall:
    def invoke(self, prompt):
        return AIMessage(content="GENERAL")


def keyword_filter(agent, question: str):
    out = agent.chat_node({"messages": [HumanMessage(content=question)]})
    f = out.get("law_filter")
    return "global" if not f or len(f) > 2 else tuple(f)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    import src.agent as agent

    real = agent.llm, agent.fast_llm
    agent.llm, agent.fast_llm = _NoToolBig(), _GeneralSmall()
    short = {st["law_name"]: st["aliases"][-1].upper() for st in G.statutes()}
    rows = []
    try:
        for c in G.cases():
            if not G.is_legal(c) or not c.get("expected_acts") or c.get("depends_on"):
                continue
            f = keyword_filter(agent, c["question"])
            ok = f == "global" or bool(set(f) & set(c["expected_acts"]))
            meta = {name: keyword_filter(agent, fn(c["question"])) == f for name, fn in VARIANTS.items()}
            rows.append({"id": c["id"], "filter": f if isinstance(f, str) else list(f), "filter_ok": ok,
                         "harmful": not ok, "metamorphic": meta})
    finally:
        agent.llm, agent.fast_llm = real

    n = len(rows)
    harmful = [r for r in rows if r["harmful"]]
    print(f"Keyword routing over {n} legal cases (real chat_node, follow-ups excluded)")
    print(f"  filter_ok       {sum(r['filter_ok'] for r in rows) / n:.0%}")
    print(f"  harmful         {len(harmful)} case(s) filter OUT the right Act")
    for r in harmful:
        print(f"      {r['id']:<36} -> {[short.get(x, x) for x in r['filter']]}")
    for name in VARIANTS:
        print(f"  metamorphic[{name}]  {sum(r['metamorphic'][name] for r in rows) / n:.0%} same filter")
    print(f"  global share {sum(r['filter'] == 'global' for r in rows) / n:.0%} (searched every Act)")

    if args.llm:
        by_id = {c["id"]: c for c in G.cases()}
        hits, total, missed = 0, 0, []
        for c in G.cases():
            if c["category"] == "safety":
                continue
            msgs = [HumanMessage(content=c["question"])]
            if c.get("depends_on"):
                p = by_id[c["depends_on"]]
                msgs = [HumanMessage(content=p["question"]),
                        AIMessage(content=" ".join(k["text"] for k in p.get("key_points", []))), *msgs]
            out = agent.router_node({"messages": msgs})
            total += 1
            hits += out["intent"] == ("CHAT" if c["category"] == "chat" else "LEGAL")
            if c.get("depends_on") and not out["is_followup"]:
                missed.append(c["id"])
        print(f"  intent accuracy (router_node, small model) {hits / total:.0%} over {total}")
        print(f"  follow-ups missed: {missed or 'none'}")

    (RESULTS / "routing_check.json").write_text(json.dumps(rows, indent=1))
    return 1 if (harmful and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
