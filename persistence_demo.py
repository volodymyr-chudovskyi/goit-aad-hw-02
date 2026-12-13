"""Демонстрація persistence через SqliteSaver (agent_state.db).

Три фази, кожна — ОКРЕМИЙ процес Python (справжній «перезапуск», а не новий об'єкт у тій самій пам'яті):
  crash   — запуск TC-003 у thread_id=persist-001; після 2-го кроку executor процес вбивається
            через os._exit(137) (імітація падіння поду; finally/atexit не виконуються);
  resume  — новий процес: get_state() показує відновлений план/крок/результати, потім
            invoke(None, config) продовжує з того самого місця до кінця;
  threads — інший thread_id (persist-002) з іншим запитом: стан незалежний від persist-001.

Запуск: python persistence_demo.py   (оркеструє всі фази, пише results/persistence_demo.json
        і runs/persistence_demo_stdout.txt)
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from langchain_core.messages import HumanMessage

from cases import TC_CASES
from plan_execute import DB_PATH, PlanExecuteAgent

HERE = Path(__file__).parent
THREAD_A, THREAD_B = "persist-001", "persist-002"
CRASH_AFTER_EXECUTOR_STEPS = 2


def snapshot(agent: PlanExecuteAgent, thread_id: str) -> dict:
    st = agent.app.get_state(agent.config(thread_id))
    v = st.values
    history = list(agent.app.get_state_history(agent.config(thread_id)))
    return {
        "thread_id": thread_id,
        "query": v["messages"][0].content if v.get("messages") else None,
        "next": list(st.next),
        "checkpoint_id": st.config["configurable"]["checkpoint_id"],
        "checkpoints_in_history": len(history),
        "plan": v.get("plan"),
        "current_step": v.get("current_step"),
        "results": [r[:160] for r in v.get("results", [])],
        "completed": v.get("completed"),
        "has_final": bool(v.get("final")),
    }


def phase_crash() -> None:
    agent = PlanExecuteAgent()
    query = TC_CASES[2]["query"]
    agent.start_log(THREAD_A, query)
    cfg = agent.config(THREAD_A)
    print(f"[crash] pid={os.getpid()} thread_id={THREAD_A}")
    executed = 0
    # durability="sync": checkpoint пишеться в SQLite ДО переходу до наступного вузла
    for update in agent.app.stream({"messages": [HumanMessage(content=query)]}, cfg,
                                   stream_mode="updates", durability="sync"):
        node = next(iter(update))
        print(f"[crash] вузол завершено: {node}")
        if node == "executor":
            executed += 1
            if executed == CRASH_AFTER_EXECUTOR_STEPS:
                print("[crash] стан у checkpoint перед падінням:")
                print(json.dumps(snapshot(agent, THREAD_A), ensure_ascii=False, indent=2))
                print("[crash] os._exit(137) — імітація падіння процесу посеред плану")
                sys.stdout.flush()
                os._exit(137)


def phase_resume() -> None:
    agent = PlanExecuteAgent()  # новий процес, новий об'єкт, той самий файл agent_state.db
    print(f"[resume] pid={os.getpid()} — відкриваю {Path(DB_PATH).name}, thread_id={THREAD_A}")
    before = snapshot(agent, THREAD_A)
    print("[resume] відновлений стан:")
    print(json.dumps(before, ensure_ascii=False, indent=2))
    out = agent.resume(THREAD_A)  # invoke(None, config) — продовжити з останнього checkpoint
    after = snapshot(agent, THREAD_A)
    print(f"[resume] завершено: виконано кроків {after['current_step']}/{len(after['plan'])}, "
          f"llm_calls у цьому процесі={out['llm_calls']}")
    print("[resume] відповідь:", out["final"]["answer"])
    Path(HERE / "results" / "persistence_resume.json").write_text(json.dumps(
        {"before": before, "after": after, "final": out["final"], "llm_calls_after_resume": out["llm_calls"],
         "elapsed_ms_after_resume": out["elapsed_ms"], "trajectory": out["trajectory"]},
        ensure_ascii=False, indent=2), encoding="utf-8")


def phase_threads() -> None:
    agent = PlanExecuteAgent()
    out = agent.run(TC_CASES[0]["query"], thread_id=THREAD_B)
    a, b = snapshot(agent, THREAD_A), snapshot(agent, THREAD_B)
    print("[threads] persist-001:", json.dumps({k: a[k] for k in ("query", "current_step", "checkpoints_in_history")},
                                               ensure_ascii=False))
    print("[threads] persist-002:", json.dumps({k: b[k] for k in ("query", "current_step", "checkpoints_in_history")},
                                               ensure_ascii=False))
    print("[threads] відповідь persist-002:", out["final"]["answer"])
    fresh = agent.app.get_state(agent.config("persist-never-used")).values
    print("[threads] невідомий thread_id -> порожній стан:", fresh == {})
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT thread_id, COUNT(*) FROM checkpoints GROUP BY thread_id ORDER BY thread_id").fetchall()
    print("[threads] thread_id у agent_state.db:", rows)
    Path(HERE / "results" / "persistence_threads.json").write_text(json.dumps(
        {"thread_a": a, "thread_b": b, "unknown_thread_state_empty": fresh == {},
         "db_threads": rows}, ensure_ascii=False, indent=2), encoding="utf-8")


def orchestrate() -> None:
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "runs").mkdir(exist_ok=True)
    log_lines, summary = [], {}
    # чистий старт демо: прибираємо попередні прогони цих thread_id (інші threads у БД не чіпаємо)
    agent = PlanExecuteAgent()
    for t in (THREAD_A, THREAD_B):
        agent.saver.delete_thread(t)
    agent.conn.close()
    for phase in ("crash", "resume", "threads"):
        t0 = time.monotonic()
        proc = subprocess.run([sys.executable, __file__, phase], capture_output=True, text=True, cwd=HERE)
        summary[phase] = {"exit_code": proc.returncode, "elapsed_ms": int((time.monotonic() - t0) * 1000)}
        log_lines.append(f"$ python persistence_demo.py {phase}   # exit code {proc.returncode}\n{proc.stdout}"
                         + (f"\n[stderr]\n{proc.stderr[-2000:]}" if proc.returncode not in (0, 137) else ""))
        print(log_lines[-1])
    (HERE / "runs" / "persistence_demo_stdout.txt").write_text("\n".join(log_lines), encoding="utf-8")
    (HERE / "results" / "persistence_demo.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    {"crash": phase_crash, "resume": phase_resume, "threads": phase_threads}.get(phase, orchestrate)()
