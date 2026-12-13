"""Прогін кейсів: Plan-and-Execute (ДЗ2) і ReAct (ДЗ1, той самий код з hw1_reuse) на тих самих запитах.

Генерує у results/:
  pe_results.json, react_results.json — результати по кейсах;
  comparison.json                     — зведення ReAct vs P&E по TC-001..005;
  rag_decisions.json                  — хто з кейсів пішов у базу знань і чи це очікувано;
  trajectories_pe.json, trajectories_react.json — повні траєкторії (TrajectoryLogger з ДЗ1).

Запуск: python run_cases.py [--skip-react] [--only TC-003,KB-001]
У batch-прогоні ризикові дії автоматично ВІДХИЛЯЮТЬСЯ (eval має бути read-only); якщо агент
запропонував rollback/scale — це видно в полі approvals.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from cases import KB_CASES, TC_CASES
from hitl import scripted_approver
from hw1_reuse.logger import save_runs

HERE = Path(__file__).parent
OUT = HERE / "results"
BATCH_DECISION = {"decision": "reject", "reason": "batch-eval: прогін тільки на читання, зміни в проді заборонені",
                  "approver": "eval-runner"}


def keyword_check(answer: str, groups: list[list[str]]) -> dict:
    low = answer.lower()
    passed = [any(k.lower() in low for k in g) for g in groups]
    return {"passed": sum(passed), "total": len(groups),
            "missing": [g for g, ok in zip(groups, passed) if not ok]}


def source_valid(src: str, calls: list[dict], kb_ids: set[str]) -> bool:
    """Чи підтверджується source реальним викликом (той самий tool і той самий service)."""
    if src.startswith("kb:"):
        return src[3:] in kb_ids
    name = src.split("(")[0].strip()
    same_tool = [c for c in calls if c["tool"] == name]
    if not same_tool:
        return False
    # лише явний аргумент service (service=x або "service": "x"); у першій версії тут був
    # r"service\W+..." і він хибно «знаходив» service у тексті query search_knowledge (TC-003: 8/9)
    m = re.search(r"(?:\bservice=|\"service\":\s*\")'?([a-z-]+)", src)
    return any(c["args"].get("service") == m.group(1) for c in same_tool) if m else True


def run_pe(cases: list[dict]) -> tuple[list[dict], list[dict]]:
    from plan_execute import PlanExecuteAgent
    agent = PlanExecuteAgent()
    results, trajs = [], []
    for c in cases:
        print(f"[P&E] {c['id']} {c['query'][:60]}...", flush=True)
        out = agent.run(c["query"], thread_id=f"eval-{c['id']}-{int(time.time())}",
                        approver=scripted_approver(BATCH_DECISION))
        final = out["final"] or {}
        calls = out["evidence_calls"]
        kb_ids = {s for e in calls for s in (e.get("kb_sources") or [])}
        sources = final.get("sources", [])
        used_kb = any(e["tool"] == "search_knowledge" for e in calls)
        results.append({
            "test_id": c["id"], "complexity": c["complexity"], "query": c["query"],
            "answer": final.get("answer"), "status": final.get("status"), "stop_reason": out["stop_reason"],
            "confidence": final.get("confidence"), "confidence_details": final.get("confidence_details"),
            "sources": sources, "dropped_sources": final.get("dropped_sources", []),
            "unverified_doc_refs": final.get("unverified_doc_refs", []),
            "sources_valid": sum(source_valid(s, calls, kb_ids) for s in sources), "sources_total": len(sources),
            "open_questions": final.get("open_questions"), "recommended_actions": final.get("recommended_actions"),
            "plan_initial": out["trajectory"]["trajectory"][0]["output"] if out["trajectory"]["trajectory"] else None,
            "plan_final": out["plan"], "replans": out["replans"], "executor_iterations": out["iterations"],
            "tool_calls": out["tool_calls"], "tool_errors": sum(e["status"] == "error" for e in calls),
            "used_kb": used_kb, "expects_kb": c["expects_kb"],
            "kb_rewrites": [e["rewritten_query"] for e in calls if e.get("rewritten_query")],
            "approvals": out["approvals"],
            "keyword_check": keyword_check(final.get("answer") or "", c["expected_keywords"]),
            "llm_calls": out["llm_calls"], "input_tokens": out["input_tokens"], "output_tokens": out["output_tokens"],
            "elapsed_ms": out["elapsed_ms"],
        })
        trajs.append(out["trajectory"])
    return results, trajs


def run_react(cases: list[dict]) -> tuple[list[dict], list[dict]]:
    from hw1_reuse.react_agent import IncidentTriageAgent
    agent = IncidentTriageAgent()
    results, trajs = [], []
    for c in cases:
        print(f"[ReAct] {c['id']} {c['query'][:60]}...", flush=True)
        out = agent.run(c["query"], run_id=c["id"])
        final = out["final"] or {}
        steps = out["trajectory"]["trajectory"]
        calls = [{"tool": tc["name"], "args": tc["args"]} for s in steps if s["node"] == "agent"
                 for tc in s.get("tool_calls", [])]
        sources = final.get("sources", [])
        tokens_in = sum(s.get("tokens", {}).get("in", 0) for s in steps)
        results.append({
            "test_id": c["id"], "complexity": c["complexity"], "query": c["query"],
            "answer": final.get("answer"), "status": final.get("status"), "stop_reason": out["stop_reason"],
            "confidence": final.get("confidence"), "sources": sources,
            "sources_valid": sum(source_valid(s, calls, set()) for s in sources), "sources_total": len(sources),
            "recommended_actions": final.get("recommended_actions"),
            "tool_calls": out["tool_calls"], "tool_errors": out["tool_errors"],
            "keyword_check": keyword_check(final.get("answer") or "", c["expected_keywords"]),
            # +1 — виклик finalize (structured output), його токени ReAct-логер ДЗ1 не рахував
            "llm_calls": out["steps"] + 1, "input_tokens_without_finalize": tokens_in,
            "elapsed_ms": out["elapsed_ms"],
        })
        trajs.append(out["trajectory"])
    return results, trajs


def compare(react: list[dict], pe: list[dict]) -> list[dict]:
    by_id = {r["test_id"]: r for r in react}
    rows = []
    for p in pe:
        r = by_id.get(p["test_id"])
        if not r:
            continue
        rows.append({
            "test_id": p["test_id"],
            "keywords": {"react": f"{r['keyword_check']['passed']}/{r['keyword_check']['total']}",
                         "pe": f"{p['keyword_check']['passed']}/{p['keyword_check']['total']}"},
            "confidence": {"react": r["confidence"], "pe": p["confidence"]},
            "sources_valid": {"react": f"{r['sources_valid']}/{r['sources_total']}",
                              "pe": f"{p['sources_valid']}/{p['sources_total']}"},
            "tool_calls": {"react": len(r["tool_calls"]), "pe": len(p["tool_calls"])},
            "llm_calls": {"react": r["llm_calls"], "pe": p["llm_calls"]},
            "elapsed_ms": {"react": r["elapsed_ms"], "pe": p["elapsed_ms"]},
            "stop_reason": {"react": r["stop_reason"], "pe": p["stop_reason"]},
        })
    return rows


def repeat(ids: list[str], n: int) -> None:
    """N повторів того самого кейсу: при temperature=0 відповіді все одно відрізняються."""
    OUT.mkdir(exist_ok=True)
    for cid in ids:
        case = next(c for c in TC_CASES + KB_CASES if c["id"] == cid)
        runs = {"pe": [], "react": []}
        for i in range(n):
            pe, _ = run_pe([case])
            react, _ = run_react([case])
            for key, rows in (("pe", pe), ("react", react)):
                r = rows[0]
                runs[key].append({"run": i + 1, "keywords": r["keyword_check"], "confidence": r["confidence"],
                                  "tool_calls": r["tool_calls"], "llm_calls": r["llm_calls"],
                                  "elapsed_ms": r["elapsed_ms"], "answer": r["answer"],
                                  "replans": r.get("replans"), "unverified_doc_refs": r.get("unverified_doc_refs")})
        summary = {}
        for key, rs in runs.items():
            summary[key] = {
                "runs": n,
                "groups_passed_per_run": [r["keywords"]["passed"] for r in rs],
                "fraud_found": sum(not any("fraud" in g for g in r["keywords"]["missing"]) for r in rs),
                "current_error_rate_12_6": sum(not any("12.6" in g for g in r["keywords"]["missing"]) for r in rs),
                "avg_llm_calls": round(sum(r["llm_calls"] for r in rs) / n, 1),
                "avg_elapsed_ms": int(sum(r["elapsed_ms"] for r in rs) / n),
            }
        (OUT / f"repeat_{cid}.json").write_text(json.dumps({"summary": summary, "runs": runs}, ensure_ascii=False,
                                                           indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-react", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--repeat", type=int, default=0,
                    help="повторити кейси з --only N разів обома агентами (стабільність), results/repeat_<id>.json")
    args = ap.parse_args()
    if args.repeat:
        return repeat(args.only.split(","), args.repeat)
    only = set(filter(None, args.only.split(",")))
    pick = lambda cs: [c for c in cs if not only or c["id"] in only]  # noqa: E731
    OUT.mkdir(exist_ok=True)

    pe, pe_trajs = run_pe(pick(TC_CASES + KB_CASES))
    (OUT / "pe_results.json").write_text(json.dumps(pe, ensure_ascii=False, indent=2), encoding="utf-8")
    save_runs(pe_trajs, OUT / "trajectories_pe.json")

    rag = [{"test_id": p["test_id"], "expects_kb": p["expects_kb"], "used_kb": p["used_kb"],
            "tools": sorted({t.split("(")[0] for t in p["tool_calls"]}), "kb_rewrites": p["kb_rewrites"],
            "decision_ok": (p["used_kb"] == bool(p["expects_kb"]))} for p in pe]
    (OUT / "rag_decisions.json").write_text(json.dumps(rag, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.skip_react:
        react, react_trajs = run_react(pick(TC_CASES))
        (OUT / "react_results.json").write_text(json.dumps(react, ensure_ascii=False, indent=2), encoding="utf-8")
        save_runs(react_trajs, OUT / "trajectories_react.json")
        rows = compare(react, pe)
        (OUT / "comparison.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\nID      kw(R/PE)   conf(R/PE)   src_valid(R/PE)  tools(R/PE) llm(R/PE) ms(R/PE)")
        for r in rows:
            print(f"{r['test_id']:<7} {r['keywords']['react']}/{r['keywords']['pe']:<8} "
                  f"{r['confidence']['react']}/{r['confidence']['pe']:<8} "
                  f"{r['sources_valid']['react']} vs {r['sources_valid']['pe']:<8} "
                  f"{r['tool_calls']['react']}/{r['tool_calls']['pe']:<6} {r['llm_calls']['react']}/{r['llm_calls']['pe']:<6} "
                  f"{r['elapsed_ms']['react']}/{r['elapsed_ms']['pe']}")

    print("\nP&E: ID      status   stop          kw    conf  KB(used/exp)  replans  llm  ms")
    for p in pe:
        print(f"     {p['test_id']:<7} {p['status']!s:<8} {p['stop_reason']!s:<13} "
              f"{p['keyword_check']['passed']}/{p['keyword_check']['total']}   {p['confidence']!s:<5} "
              f"{p['used_kb']!s:<5}/{p['expects_kb']!s:<6}  {p['replans']:<7}  {p['llm_calls']:<4} {p['elapsed_ms']}")


if __name__ == "__main__":
    main()
