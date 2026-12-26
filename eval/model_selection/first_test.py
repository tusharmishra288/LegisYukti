"""
Stage 2 smoke test - one model, one golden question, raw output and cost (as
llm-sql-eval/first_test.py). Run it for every candidate before the full run: it catches
wrong slugs, missing tool support and providers that return empty answers.

    python -m eval.model_selection.first_test --model openrouter:google/gemini-2.5-flash-lite
    python -m eval.model_selection.first_test --model openrouter:google/gemma-3-12b-it --small
    python -m eval.model_selection.first_test --all          # every BIG and SMALL candidate
    python -m eval.model_selection.first_test --find gemma-3 # look up OpenRouter slugs + prices
"""
import argparse
import json
import urllib.request

from eval.common import goldens as G


def find(text: str):
    req = urllib.request.Request("https://openrouter.ai/api/v1/models", headers={"User-Agent": "legisyukti-eval"})
    for m in json.load(urllib.request.urlopen(req, timeout=30))["data"]:
        if text.lower() in m["id"].lower() or text.lower() in m.get("name", "").lower():
            p = m.get("pricing", {})
            tools = "tools" in (m.get("supported_parameters") or [])
            print(f"openrouter:{m['id']:<55} ctx={m.get('context_length'):>8}  "
                  f"${float(p.get('prompt') or 0) * 1e6:.3f}/${float(p.get('completion') or 0) * 1e6:.3f} per M  tools={tools}")


def smoke(spec: str, small: bool, case: dict, show: bool = True) -> bool:
    from eval.model_selection import tasks as T
    print(f"\n{'SMALL' if small else 'BIG'}  {spec}\nQUESTION: {case['question']}\n" + "-" * 70)
    if small:
        with T.use_models(small=spec):
            r = T.small_intent(spec, case, {}, {})
            print(f"intent={r['intent']} follow-up={r['is_followup']}  {r['latency_s']}s  ${r['cost_usd'] or 0:.6f}  {r['error'] or ''}")
            w = T.small_rewrite(spec, case, None)
            print(f"rewrite hit={w['hit']}  {w['latency_s']}s  ${w['cost_usd'] or 0:.6f}  {w['error'] or ''}")
        return not (r["error"] or w["error"]) and r["intent"] in ("LEGAL", "CHAT")
    import src.agent as agent
    ctx = agent.retrieve_legal_context.invoke({"query": case["question"], "law_filter": None})
    with T.use_models(big=spec):
        t = T.big_tool_call(spec, case)
        r = T.big_answer(spec, case, {case["id"]: {"context": ctx, "answer": ""}}, {})
    print(f"tool call valid={t['valid']} ({t['n_calls']} calls)  {t['latency_s']}s  {t['error'] or ''}")
    if show:
        print(r["error"] or r["answer"][:1500])
    print("-" * 70 + f"\nanswer {r['latency_s']}s  tokens {r['tokens_in']} in / {r['tokens_out']} out  ${r['cost_usd'] or 0:.5f}")
    return bool(t["valid"]) and not r["error"] and len(r["answer"]) > 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--small", action="store_true", help="test the small-model tasks instead")
    ap.add_argument("--case", default="ni-cheque-bounce")
    ap.add_argument("--all", action="store_true", help="smoke-test every candidate in candidates.py")
    ap.add_argument("--find")
    a = ap.parse_args()
    if a.find:
        return find(a.find)
    case = next(c for c in G.cases() if c["id"] == a.case)
    if a.all:
        from eval.model_selection import candidates as K
        results = [(n, s, smoke(s, False, case, show=False)) for n, s in K.BIG]
        results += [(n, s, smoke(s, True, case)) for n, s in K.SMALL]
        print("\n" + "=" * 70)
        for n, s, ok in results:
            print(f"  {'OK  ' if ok else 'FAIL'} {n:<26} {s}")
        return 0 if all(ok for *_, ok in results) else 1
    return 0 if smoke(a.model, a.small, case) else 1


if __name__ == "__main__":
    raise SystemExit(main())
