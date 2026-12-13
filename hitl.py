"""Human-in-the-Loop: approval gate для ризикових дій (rollback_deployment, scale_service).

Чому окремий вузол, а не interrupt() усередині executor:
після Command(resume=...) LangGraph перезапускає вузол З ПОЧАТКУ. Якби interrupt() стояв
в executor, при resume заново викликалась би LLM, і вона могла б запропонувати ІНШІ аргументи,
ніж ті, що бачила людина. Тому executor лише готує pending_action (з dry-run прев'ю), а цей
вузол детермінований: до interrupt() тут немає жодних викликів LLM чи side effects.

Формат рішення людини (значення для Command(resume=...)):
    {"decision": "approve", "approver": "oncall:v.chudovskyi"}
    {"decision": "reject",  "reason": "...", "approver": "..."}
    {"decision": "edit",    "args": {"replicas": 8}, "reason": "...", "approver": "..."}
"""

from __future__ import annotations

import json
from typing import Callable

from langgraph.types import interrupt

from ops_tools import OPS_BY_NAME

DECISIONS = ("approve", "reject", "edit")


def normalize_decision(raw) -> dict:
    """Привести відповідь людини до єдиного формату. Незрозуміла відповідь = reject (fail-safe)."""
    if isinstance(raw, str):
        raw = {"decision": raw}
    if not isinstance(raw, dict):
        return {"decision": "reject", "reason": f"некоректна відповідь: {raw!r}", "approver": None}
    d = str(raw.get("decision", "")).strip().lower()
    if d in ("y", "yes", "так", "approved"):
        d = "approve"
    if d not in DECISIONS:
        return {"decision": "reject", "reason": f"невідоме рішення '{d}'", "approver": raw.get("approver")}
    return {"decision": d, "args": raw.get("args") or {}, "reason": raw.get("reason"),
            "approver": raw.get("approver") or "oncall"}


def build_request(pending: dict) -> dict:
    """Що бачить людина: дія, аргументи, обґрунтування агента, dry-run прев'ю."""
    args = pending["args"]
    return {
        "type": "approval_request",
        "tool": pending["tool"],
        "args": args,
        "plan_step": pending["step"],
        "agent_reason": args.get("reason"),
        "dry_run_preview": pending["preview"],
        "options": list(DECISIONS),
        "message": (f"Агент пропонує ризикову дію {pending['tool']}("
                    + ", ".join(f"{k}={v}" for k, v in args.items() if k != "reason")
                    + f"). Dry-run: {json.dumps(pending['preview'], ensure_ascii=False)}. approve / reject / edit?"),
    }


def make_approval_node(log_step: Callable):
    """Створити вузол approval. log_step — TrajectoryLogger.log_step агента."""

    def approval_node(state) -> dict:
        pending = state["pending_action"]
        idx = pending["step_index"]
        request = build_request(pending)
        # ── INTERRUPT: граф зупиняється, стан пишеться в SqliteSaver ────────────
        raw = interrupt(request)
        decision = normalize_decision(raw)

        tool = OPS_BY_NAME[pending["tool"]]
        args = dict(pending["args"])
        executed, status = False, "ok"
        if decision["decision"] == "reject":
            output = f"Дію НЕ виконано: людина відхилила ({decision.get('reason') or 'без причини'})."
        else:
            if decision["decision"] == "edit":
                args.update(decision["args"])
            try:
                output = tool.invoke({**args, "dry_run": False, "approved_by": decision["approver"]})
                executed = True
            except Exception as e:  # noqa: BLE001 — відредаговані параметри можуть не пройти валідацію
                output, status = f"Error: відредаговані параметри відхилено валідацією: {e}", "error"

        record = {"tool": pending["tool"], "args": args, "proposed_args": pending["args"],
                  "decision": decision["decision"], "reason": decision.get("reason"),
                  "approver": decision.get("approver"), "executed": executed}
        log_step("approval", request["message"], {"decision": decision, "executed": executed, "output": output})
        evidence = list(pending.get("evidence_so_far", []))
        if executed or status == "error":
            src = f"{pending['tool']}(" + ", ".join(f"{k}={v}" for k, v in args.items() if k != "reason") + ")"
            evidence.append({"step": idx + 1, "tool": pending["tool"], "args": args, "status": status,
                             "source_id": src, "output": output[:1500]})
        summary = (f"Крок {idx+1} ({pending['step']}): запропоновано {pending['tool']} "
                   f"{json.dumps(pending['args'], ensure_ascii=False)}; рішення людини: {decision['decision']}"
                   + (f" (причина: {decision['reason']})" if decision.get("reason") else "")
                   + f"; результат: {output}")
        return {"pending_action": None, "current_step": idx + 1, "results": [summary],
                "evidence": evidence, "approvals": [record]}

    return approval_node


def cli_approver(payload: dict) -> dict:
    """Інтерактивне підтвердження з терміналу (python plan_execute.py "...")."""
    print("\n=== ПОТРІБНЕ ПІДТВЕРДЖЕННЯ ===")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    ans = input("approve / reject / edit > ").strip().lower()
    if ans == "edit":
        new_args = json.loads(input('Нові аргументи JSON, напр. {"replicas": 8} > ') or "{}")
        return {"decision": "edit", "args": new_args, "reason": input("Причина > "), "approver": "oncall:cli"}
    if ans == "reject":
        return {"decision": "reject", "reason": input("Причина > "), "approver": "oncall:cli"}
    return {"decision": ans, "approver": "oncall:cli"}


def scripted_approver(decision: dict, log: list | None = None) -> Callable[[dict], dict]:
    """Approver для демо/тестів: завжди повертає задане рішення і запам'ятовує запити."""

    def _approve(payload: dict) -> dict:
        if log is not None:
            log.append(payload)
        return decision

    return _approve
