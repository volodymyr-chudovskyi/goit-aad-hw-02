"""Демонстрація HITL: approve / reject / edit для ризикових дій.

Кожен сценарій:
  1) agent.run(...) БЕЗ approver -> граф зупиняється на interrupt() у вузлі approval;
  2) показуємо, що бачить людина (payload interrupt) і стан з checkpoint (get_state: next, tasks);
  3) agent.resume(thread_id, decision) == app.invoke(Command(resume=decision), config);
  4) перевіряємо побічний ефект: журнал змін ops_actions.jsonl і стан mock-кластера.

Запуск: python hitl_demo.py  -> results/hitl_demo.json, runs/hitl_demo_stdout.txt
"""

from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from cases import HITL_ROLLBACK_QUERY, HITL_SCALE_QUERY
from ops_tools import OPS_LOG, cluster_state, reset_cluster
from plan_execute import PlanExecuteAgent

HERE = Path(__file__).parent

SCENARIOS = [
    {"id": "HITL-APPROVE", "thread_id": "hitl-approve", "query": HITL_ROLLBACK_QUERY,
     "decision": {"decision": "approve", "approver": "oncall:v.chudovskyi"}},
    {"id": "HITL-REJECT", "thread_id": "hitl-reject", "query": HITL_ROLLBACK_QUERY,
     "decision": {"decision": "reject", "approver": "oncall:v.chudovskyi",
                  "reason": "change freeze розпродажу, SRE lead не дав другого підтвердження; "
                            "команда Checkout за 10 хв викатить конфіг з timeout 5000 мс"}},
    {"id": "HITL-EDIT", "thread_id": "hitl-edit", "query": HITL_SCALE_QUERY,
     "decision": {"decision": "edit", "approver": "oncall:v.chudovskyi", "args": {"replicas": 8},
                  "reason": "бюджет: 8 реплік вручну, решту добере HPA"}},
]


def ops_log_lines() -> int:
    return len(OPS_LOG.read_text(encoding="utf-8").splitlines()) if OPS_LOG.exists() else 0


def run_scenario(agent: PlanExecuteAgent, sc: dict) -> dict:
    reset_cluster()
    agent.saver.delete_thread(sc["thread_id"])  # повторний запуск демо — з чистого thread
    print(f"\n==================== {sc['id']} (thread_id={sc['thread_id']}) ====================")
    print("Запит:", sc["query"])
    first = agent.run(sc["query"], thread_id=sc["thread_id"])
    print("Статус після першого invoke:", first["status"])
    print("План:", json.dumps(first["plan"], ensure_ascii=False, indent=1))
    rec = {"id": sc["id"], "thread_id": sc["thread_id"], "query": sc["query"], "first_status": first["status"],
           "plan": first["plan"], "first_llm_calls": first["llm_calls"]}
    if first["status"] != "waiting_approval":
        print("!! агент не запропонував ризикову дію")
        rec["final"] = first["final"]
        return rec

    st = agent.app.get_state(agent.config(sc["thread_id"]))
    print("get_state().next:", st.next)
    print("Interrupt payload (те, що бачить людина):")
    print(json.dumps(first["interrupt"], ensure_ascii=False, indent=2))
    log_before, cluster_before = ops_log_lines(), cluster_state()

    print("Рішення людини -> Command(resume=...):", json.dumps(sc["decision"], ensure_ascii=False))
    out = agent.resume(sc["thread_id"], decision=sc["decision"])
    log_after, cluster_after = ops_log_lines(), cluster_state()
    svc = first["interrupt"]["args"]["service"]
    print(f"Журнал змін ops_actions.jsonl: {log_before} -> {log_after} рядків")
    print(f"Кластер {svc}: {cluster_before[svc]} -> {cluster_after[svc]}")
    print("Approvals:", json.dumps(out["approvals"], ensure_ascii=False))
    print("Відповідь агента:", out["final"]["answer"])
    print("Рекомендації:", json.dumps(out["final"]["recommended_actions"], ensure_ascii=False))
    rec.update({
        "next_at_interrupt": list(st.next),
        "interrupt": first["interrupt"],
        "decision": sc["decision"],
        "ops_log_lines": [log_before, log_after],
        "tool_executed": log_after > log_before,
        "cluster_before": cluster_before[svc], "cluster_after": cluster_after[svc],
        "approvals": out["approvals"],
        "results_after_resume": out["results"],
        "final": out["final"],
        "llm_calls_after_resume": out["llm_calls"],
        "trajectory_first": first["trajectory"], "trajectory_resume": out["trajectory"],
    })
    return rec


def main() -> None:
    agent = PlanExecuteAgent()
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            sys.__stdout__.write(s)
            buf.write(s)
            return len(s)

    with redirect_stdout(Tee()):
        records = [run_scenario(agent, sc) for sc in SCENARIOS]
        print("\nПідсумок:")
        for r in records:
            print(f"  {r['id']:<13} interrupt={r['first_status'] == 'waiting_approval'} "
                  f"executed={r.get('tool_executed')} {r.get('cluster_before')} -> {r.get('cluster_after')}")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "runs").mkdir(exist_ok=True)
    (HERE / "results" / "hitl_demo.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (HERE / "runs" / "hitl_demo_stdout.txt").write_text(buf.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    main()
