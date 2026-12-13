"""Plan-and-Execute агент для triage інцидентів (розвиток ReAct-агента з ДЗ1).

Граф (LangGraph):

    START -> planner -> executor --(ризикова дія)--> approval --+
                          |   ^                                  |
                          |   +----------- replanner <-----------+
                          +-----------------> replanner
                                            |
                                  (finish / ліміти) -> reporter -> END

* planner   — Plan(goal, steps) через with_structured_output;
* executor  — виконує ОДИН крок плану: LLM з bind_tools (4 tools з ДЗ1 + search_knowledge +
              «пропозиції» ризикових дій), до 3 раундів tool calls у межах кроку;
* approval  — HITL (hitl.py): interrupt() з dry-run прев'ю, approve / reject / edit;
* replanner — ReplanDecision(action=continue|replan|finish, updated_steps, reasoning);
* reporter  — фінальна відповідь. Sources і confidence рахуються КОДОМ із реальних
              tool calls (виправлення помилок ДЗ1: вигадані sources, confidence 0.95 «зі стелі»).

Persistence: SqliteSaver (agent_state.db), thread_id = сесія/інцидент.
Перевикористано з ДЗ1: tools, RunGuard, LoopDetector, TrajectoryLogger (пакет hw1_reuse).
"""

from __future__ import annotations

import json
import operator
import os
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from hitl import make_approval_node
from hw1_reuse.logger import TrajectoryLogger
from hw1_reuse.safety import LoopDetector, RunGuard
from hw1_reuse.tools import ALL_TOOLS as HW1_TOOLS
from hw1_reuse.tools import KNOWN_SERVICES
from knowledge import search_knowledge
from ops_tools import OPS_BY_NAME, PROPOSAL_TOOLS, RISKY_TOOLS

load_dotenv()

HERE = Path(__file__).parent
DB_PATH = os.getenv("AGENT_STATE_DB", str(HERE / "agent_state.db"))
MODEL_NAME = os.getenv("AGENT_MODEL", "gpt-4.1-mini")

MAX_EXECUTOR_ITERATIONS = 12   # RunGuard.max_steps: скільки кроків плану можна виконати за запит
TIMEOUT_S = 240.0              # RunGuard.timeout_s: бюджет часу одного процесу
MAX_TOOL_ROUNDS = 2            # раундів tool calls у межах кроку (2-й — щоб виправити помилку валідації)
MAX_REPLANS = 3                # скільки разів можна змінити план

SAFE_TOOLS = [*HW1_TOOLS, search_knowledge]
SAFE_BY_NAME = {t.name: t for t in SAFE_TOOLS}


# ── Structured outputs ────────────────────────────────────────────────────

class Plan(BaseModel):
    """План виконання задачі."""

    goal: str = Field(description="Головна ціль задачі одним реченням")
    steps: list[str] = Field(
        description="1-6 конкретних кроків. Кожен крок — одна дія з назвою tool, "
                    "напр. '[get_service_metrics] метрики checkout-service за 15 хв'"
    )


class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""

    action: Literal["continue", "replan", "finish"] = Field(
        description="continue = виконати наступний крок як є; replan = замінити ЗАЛИШОК плану; "
                    "finish = ціль досягнута (або далі рухатися немає сенсу)"
    )
    updated_steps: list[str] | None = Field(
        default=None, description="Нові кроки замість невиконаних (лише для action=replan)"
    )
    reasoning: str = Field(description="Коротке пояснення рішення з посиланням на результати")


class Finding(BaseModel):
    """Одне твердження фінальної відповіді та кроки, що його підтверджують."""

    claim: str = Field(description="Твердження (факт або висновок)")
    evidence_steps: list[int] = Field(description="Номери кроків (1-based), результати яких це підтверджують")


class FinalReport(BaseModel):
    """Фінальна відповідь on-call інженеру."""

    answer: str = Field(description="Відповідь українською з конкретними числами з результатів кроків")
    findings: list[Finding] = Field(description="Ключові твердження відповіді з доказами")
    open_questions: list[str] = Field(description="Що НЕ перевірено або лишилося невизначеним (може бути порожнім)")
    recommended_actions: list[str] = Field(description="Рекомендовані дії (порожній список, якщо не потрібні)")
    cited_sources: list[str] = Field(description="Id джерел ЛИШЕ з наданого переліку allowed_sources")


# ── State ─────────────────────────────────────────────────────────────────

class PlanExecuteState(TypedDict, total=False):
    messages: Annotated[list, operator.add]
    goal: str
    plan: list[str]                                  # повний план (виконані + залишок)
    current_step: int                                # індекс наступного кроку (0-based)
    results: Annotated[list[str], operator.add]      # короткі підсумки виконаних кроків
    evidence: Annotated[list[dict], operator.add]    # кожен реальний tool call (для sources)
    approvals: Annotated[list[dict], operator.add]   # журнал HITL-рішень
    call_signatures: Annotated[list[str], operator.add]  # для LoopDetector між кроками
    pending_action: dict | None                      # ризикова дія, що чекає approval
    iterations: int
    replans: int
    stop_reason: str | None
    completed: bool
    final: dict | None


# ── Промпти ───────────────────────────────────────────────────────────────

PLANNER_PROMPT = """Ти — планувальник асистента чергового SRE (triage інцидентів).
Сервіси: payments-api, checkout-service, cart-service, inventory-service, auth-service.
Інструменти виконавця:
- get_service_metrics(service, window_minutes) — живі метрики; для ПОТОЧНОГО стану вікно 5-15 хв;
- search_logs(service, level, query) — агреговані логи за 60 хв;
- get_recent_deploys(service, hours) — деплої і rollback_target;
- check_dependency_health(service) — стан залежностей (fraud-scoring, БД тощо видно лише тут);
- search_knowledge(query) — база знань: runbooks, політики ескалації/змін, постмортеми, каталог сервісів;
- rollback_deployment / scale_service — РИЗИКОВІ дії, виконуються лише після підтвердження людини.

Правила планування:
1. Простий запит про одну метрику — 1 крок, без бази знань.
2. Питання про процедури, політики, власників, кількість реплік — крок search_knowledge (живі дані не потрібні).
3. Розслідування інциденту: метрики (коротке вікно) -> пошук runbook/постмортему в базі знань
   (щоб далі діяти за процедурою) -> деплої -> логи помилок -> залежності.
4. Ризикову дію додавай ОКРЕМИМ останнім кроком тоді, коли користувач просить її ВИКОНАТИ
   («відкоти», «масштабуй»), у тому числі умовно («якщо підтвердиться — відкоти»): умову перевірять
   попередні кроки, а людина все одно підтверджує дію. Якщо просять лише «запропонуй/що робити» —
   дія йде в рекомендації, не в план.
5. 1-6 кроків, кожен — одна перевірювана дія з назвою tool у квадратних дужках."""

EXECUTOR_PROMPT = """Ти — виконавець ОДНОГО кроку плану triage інциденту.
Правила:
1. Виконуй лише поточний крок: виклич tool(s), названі в кроці, і не забігай наперед
   (наступні кроки виконає система). Незалежні виклики в межах кроку — паралельно.
2. Не вигадуй даних: усі числа — лише з результатів tools.
3. Для поточного стану сервісу бери вікно 5-15 хв, якщо крок не вказує інше.
4. Ризикові дії (rollback_deployment, scale_service) пропонуй лише якщо поточний крок цього вимагає;
   система сама покаже людині dry-run і попросить підтвердження.
5. Якщо tool повернув помилку валідації — виправ аргументи один раз або поясни, чому крок неможливий.
6. Наприкінці дай підсумок кроку 2-4 реченнями з конкретними числами, версіями, id документів
   (source_id з бази знань). Без запитань до користувача і без планів на наступні кроки."""

REPLANNER_PROMPT = """Ти — replanner агента triage інцидентів. Після кожного кроку вирішуєш, що далі.
ГОЛОВНЕ: не розширюй задачу понад запит користувача. Якщо запит простий (значення метрики, факт,
порівняння, політика) і відповідь уже отримана — одразу finish, навіть якщо в даних видно інші аномалії
(їх згадає фінальна відповідь). Поглиблене розслідування — лише коли користувач просить знайти причину.
ВИНЯТОК: якщо користувач прямо просив ВИКОНАТИ дію (rollback, масштабування) і умова для неї підтверджена
даними, finish до кроку з цією дією заборонений — continue. Умова «проблему спричинив реліз» підтверджена
(критерії RB-102), якщо помилки почалися протягом 15 хв після деплою і логи вказують на зміну з цього релізу,
навіть якщо є додаткові фактори (наприклад, повільна залежність) — їх варто згадати, але вони не скасовують дію. Ти не виконуєш дію сам: система покаже
людині dry-run і спитає підтвердження, тож пропустити крок означає не виконати прохання користувача.
- continue: залишок плану досі має сенс;
- replan: результати відкрили новий слід або крок провалився. Приклади: залежність має status degraded
  чи p99 набагато вищий за p95 — додай крок перевірки ЇЇ залежностей (check_dependency_health для неї);
  tool повернув помилку — заміни крок; людина відхилила ризикову дію — НЕ пропонуй її знову,
  натомість додай альтернативу (наприклад, пошук процедури ескалації) або заверши;
- replan також тоді, коли runbook/постмортем із бази знань вимагає перевірки, якої немає в плані
  (наприклад, «перевірити залежності залежності на рівень глибше») — додай її;
- finish: зібрано достатньо даних для відповіді на запит (залишок плану не потрібен) або план вичерпано.
  Коли користувач просить знайти причину інциденту, НЕ завершуй, поки кожна аномальна залежність (degraded або p99 >> p95)
  не перевірена на рівень глибше і поки залишок плану містить ще не виконаний пошук runbook.
  Обмеження: get_service_metrics/search_logs/get_recent_deploys/check_dependency_health приймають ЛИШЕ
  сервіси каталогу (payments-api, checkout-service, cart-service, inventory-service, auth-service).
  fraud-scoring, acquirer-gateway, postgres-* — це залежності: їхній стан видно лише через
  check_dependency_health батьківського сервісу; глибше перевіряти нічим, тож не плануй таких кроків.
- Якщо користувач питає «що робити», а mitigation-runbook для знайденої причини (rollback, fraud-scoring,
  таймаути) ще не шукали в базі знань — додай ОДИН крок search_knowledge, потім finish.
updated_steps (для replan) — ПОВНИЙ новий залишок плану у форматі '[tool] опис', максимум 4; ризикову
дію, яку просив користувач, залиш у кінці.
Не додавай кроки, які повторюють уже виконані з тими самими аргументами."""

REPORTER_PROMPT = """Сформуй фінальну відповідь on-call інженеру на основі ЛИШЕ результатів кроків.
Мова всіх полів — українська.
- answer: коротко, з числами. Для розслідування інциденту — поточні ключові метрики (error rate, latency),
  root cause (усі рівні ланцюжка причин), докази, дія з посиланням на runbook (id документа).
- findings: кожне ключове твердження + номери кроків, що його підтверджують. Якщо твердження
  не підтверджене жодним кроком — не включай його у findings, а винеси в open_questions.
- open_questions: лише факти, які вплинули б на висновок, але НЕ були перевірені (не запитання
  до користувача і не пропозиції). Якщо все ключове перевірено — порожній список.
- cited_sources: тільки id з allowed_sources, нічого не вигадуй. У тексті згадуй лише ті id
  документів бази знань (RB-..., POL-..., PM-..., SVC-...), що є в allowed_sources.
- Якщо в «Рішення людини (HITL)» є записи — явно скажи, яку дію виконано або відхилено і чому.
  Якщо записів немає — нічого про виконання дій не пиши."""


def _fmt_args(args: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in args.items())


def _source_id(name: str, args: dict) -> str:
    return f"{name}({_fmt_args(args)})"


def compute_confidence(report: FinalReport, evidence: list[dict], stop_reason: str | None) -> tuple[float, dict]:
    """Евристична впевненість, яку рахує КОД, а не модель.

    base = 0.3 + 0.6 * (частка findings з валідними доказами)
    -0.1 за кожне open_question (макс -0.3), -0.05 за кожну помилку tool (макс -0.15),
    стеля 0.5, якщо виконання зупинив запобіжник (max_steps / loop / timeout).
    """
    ok_steps = {e["step"] for e in evidence if e["status"] == "ok"}
    supported = [f for f in report.findings if any(s in ok_steps for s in f.evidence_steps)]
    share = len(supported) / len(report.findings) if report.findings else 0.0
    errors = sum(1 for e in evidence if e["status"] == "error")
    conf = 0.3 + 0.6 * share
    conf -= min(0.3, 0.1 * len(report.open_questions))
    conf -= min(0.15, 0.05 * errors)
    if stop_reason:
        conf = min(conf, 0.5)
    conf = round(max(0.05, min(0.95, conf)), 2)
    return conf, {"findings": len(report.findings), "supported": len(supported),
                  "open_questions": len(report.open_questions), "tool_errors": errors,
                  "stop_reason": stop_reason}


def dependency_hints(evidence: list[dict]) -> list[str]:
    """Детерміновані підказки для replanner: аномальні залежності, які ще не перевірені на рівень глибше.

    У ДЗ1 агент бачив у payments-api p99=1250 мс при p95=180 мс і НЕ копав глибше (fraud-scoring
    лишився непоміченим). LLM-replanner теж інколи це пропускає (див. README, повтори TC-003),
    тому правило з runbook RB-101 п.4 перевіряється кодом і подається як факт у промпт.
    """
    checked = {e["args"].get("service") for e in evidence
               if e["tool"] == "check_dependency_health" and e["status"] == "ok"}
    hints = []
    for e in evidence:
        if e["tool"] != "check_dependency_health" or e["status"] != "ok":
            continue
        try:
            deps = json.loads(e["output"])["dependencies"]
        except (ValueError, KeyError):
            continue
        for d in deps:
            anomalous = d.get("status") != "healthy" or d.get("p99_ms", 0) >= 3 * max(1, d.get("p95_ms", 0))
            if anomalous and d["name"] in KNOWN_SERVICES and d["name"] not in checked:
                hints.append(f"{d['name']}: status={d.get('status')}, p95={d.get('p95_ms')} мс, p99={d.get('p99_ms')} мс — "
                             f"її залежності ще не перевірено (check_dependency_health(service={d['name']}))")
    return hints


class PlanExecuteAgent:
    """Plan-and-Execute агент з SqliteSaver, RAG і HITL."""

    def __init__(self, llm=None, db_path: str = DB_PATH, max_iterations: int = MAX_EXECUTOR_ITERATIONS,
                 timeout_s: float = TIMEOUT_S):
        if llm is None:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model=MODEL_NAME, temperature=0, timeout=40, max_retries=1)
        self.llm = llm
        self.max_iterations = max_iterations
        self.timeout_s = timeout_s
        self.planner_llm = llm.with_structured_output(Plan, include_raw=True)
        self.replanner_llm = llm.with_structured_output(ReplanDecision, include_raw=True)
        self.reporter_llm = llm.with_structured_output(FinalReport, include_raw=True)
        self.executor_llm = llm.bind_tools([*SAFE_TOOLS, *PROPOSAL_TOOLS])
        # check_same_thread=False — LangGraph може писати checkpoint з іншого потоку
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.saver = SqliteSaver(self.conn)
        self.log: TrajectoryLogger = TrajectoryLogger("init", "")
        self.guard = RunGuard(max_steps=max_iterations, timeout_s=timeout_s)
        self.stats = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0}
        self.app = self._build_graph().compile(checkpointer=self.saver)

    # ── утиліти ──────────────────────────────────────────────────────────
    def _count(self, msg) -> dict:
        self.stats["llm_calls"] += 1
        usage = getattr(msg, "usage_metadata", None) or {}
        self.stats["input_tokens"] += usage.get("input_tokens", 0)
        self.stats["output_tokens"] += usage.get("output_tokens", 0)
        return {"input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0)}

    def _structured(self, runnable, prompt) -> tuple[Any, dict]:
        out = runnable.invoke(prompt)
        tokens = self._count(out["raw"])
        if out.get("parsing_error"):
            raise RuntimeError(f"structured output parsing error: {out['parsing_error']}")
        return out["parsed"], tokens

    # ── вузли ────────────────────────────────────────────────────────────
    def _planner(self, state: PlanExecuteState) -> dict:
        t0 = time.monotonic()
        query = state["messages"][0].content
        plan, tokens = self._structured(
            self.planner_llm, [SystemMessage(content=PLANNER_PROMPT), HumanMessage(content=query)]
        )
        self.log.log_step("planner", query, plan.model_dump(), duration_ms=int((time.monotonic() - t0) * 1000),
                          extra={"tokens": tokens})
        return {"goal": plan.goal, "plan": plan.steps, "current_step": 0, "iterations": 0, "replans": 0,
                "completed": False, "pending_action": None, "stop_reason": None,
                "messages": [AIMessage(content="План:\n" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(plan.steps)))]}

    def _executor(self, state: PlanExecuteState) -> dict:
        t0 = time.monotonic()
        idx, plan = state["current_step"], state["plan"]
        stop = self.guard.check(state.get("iterations", 0))  # max_steps / timeout з ДЗ1
        if stop:
            self.log.log_step("guard", {"iterations": state.get("iterations", 0)}, stop)
            return {"stop_reason": stop, "completed": True}
        if idx >= len(plan):
            return {"completed": True}

        step = plan[idx]
        prev = "\n".join(state.get("results", [])) or "(ще немає)"
        rejected = [a for a in state.get("approvals", []) if a["decision"] == "reject"]
        rejected_txt = "\n".join(f"- {a['tool']}({_fmt_args(a['args'])}): {a.get('reason')}" for a in rejected)
        msgs = [SystemMessage(content=EXECUTOR_PROMPT),
                HumanMessage(content=f"Ціль: {state['goal']}\nПоточний крок {idx+1}/{len(plan)}: {step}\n"
                                     f"Результати попередніх кроків:\n{prev}"
                                     + (f"\nВідхилені людиною дії (не пропонувати знову):\n{rejected_txt}" if rejected else ""))]
        detector = LoopDetector()
        detector.recent_calls = list(state.get("call_signatures", []))
        new_sigs, evidence, tool_names = [], [], []
        summary = ""
        # Якщо крок плану — ризикова дія, змушуємо модель викликати саме цей tool (tool_choice).
        # Без цього gpt-4.1-mini інколи «описувала» масштабування словами і крок мовчки пропадав.
        decided = {a["tool"] for a in state.get("approvals", [])}
        forced = next((t for t in RISKY_TOOLS if t in step and t not in decided), None)
        for _round in range(MAX_TOOL_ROUNDS):
            runnable = self.executor_llm
            if forced:
                runnable = self.llm.bind_tools([*SAFE_TOOLS, *PROPOSAL_TOOLS], tool_choice=forced)
            ai = runnable.invoke(msgs)
            tokens = self._count(ai)
            msgs.append(ai)
            if not ai.tool_calls:
                summary = ai.content
                break
            round_errors = 0
            for tc in ai.tool_calls:
                name, args = tc["name"], tc["args"]
                tool_names.append(name)
                if detector.check(name, args):
                    new_sigs.append(detector.recent_calls[-1])
                    self.log.log_step("guard", _source_id(name, args), "loop_detected")
                    return {"stop_reason": "loop_detected", "completed": True, "call_signatures": new_sigs,
                            "evidence": evidence, "iterations": state.get("iterations", 0) + 1,
                            "results": [f"Крок {idx+1}: зупинено LoopDetector — {name} з тими самими "
                                        f"аргументами 3 рази поспіль; дані не змінюються."]}
                new_sigs.append(detector.recent_calls[-1])
                if name in RISKY_TOOLS:
                    pending = self._prepare_risky(name, args, rejected, msgs, tc, idx, step)
                    if pending:  # валідна пропозиція -> на approval (HITL)
                        pending["evidence_so_far"] = evidence
                        self.log.log_step("executor", step, {"pending_action": pending["tool"], "args": args},
                                          tool_calls=tool_names, duration_ms=int((time.monotonic() - t0) * 1000),
                                          extra={"tokens": tokens})
                        return {"pending_action": pending, "call_signatures": new_sigs,
                                "iterations": state.get("iterations", 0) + 1}
                    round_errors += 1  # пропозиція не пройшла dry-run валідацію
                    continue
                rec = self._run_safe(name, args, tc, msgs, idx + 1)
                round_errors += rec["status"] == "error"
                evidence.append(rec)
            if not round_errors:
                break  # tools кроку відпрацювали — далі лише підсумок, без нових викликів
        if not summary:
            # підсумок просимо в LLM БЕЗ tools: так модель фізично не може «забігти» на наступні кроки
            msgs.append(HumanMessage(content="Підсумуй результат поточного кроку 2-4 реченнями з числами."))
            ai = self.llm.invoke(msgs)
            self._count(ai)
            summary = ai.content

        self.log.log_step("executor", step, summary, tool_calls=tool_names,
                          duration_ms=int((time.monotonic() - t0) * 1000))
        return {"current_step": idx + 1, "iterations": state.get("iterations", 0) + 1,
                "results": [f"Крок {idx+1} ({step}): {summary}"], "evidence": evidence,
                "call_signatures": new_sigs, "messages": [AIMessage(content=f"Крок {idx+1}: {summary}")]}

    def _run_safe(self, name: str, args: dict, tc: dict, msgs: list, step_no: int) -> dict:
        """Виконати read-only tool; помилки валідації повертаються LLM як ToolMessage (як у ДЗ1)."""
        tool = SAFE_BY_NAME.get(name)
        try:
            if tool is None:
                raise ValueError(f"Невідомий tool {name}")
            output, status = tool.invoke(args), "ok"
        except Exception as e:  # noqa: BLE001 — помилку віддаємо моделі, граф не падає
            output, status = f"Error: {e}", "error"
        msgs.append(ToolMessage(content=output, tool_call_id=tc["id"], status="success" if status == "ok" else "error"))
        rec = {"step": step_no, "tool": name, "args": args, "status": status,
               "source_id": _source_id(name, args), "output": output[:1500]}
        if name == "search_knowledge" and status == "ok":
            data = json.loads(output)
            rec["kb_sources"] = [r["source_id"] for r in data["results"]]
            rec["rewritten_query"] = data.get("rewritten_query")
        return rec

    def _prepare_risky(self, name, args, rejected, msgs, tc, idx, step) -> dict | None:
        """Dry-run ризикової дії. Повертає pending_action або None (тоді модель отримує помилку)."""
        if any(a["tool"] == name and a["args"].get("service") == args.get("service") for a in rejected):
            msgs.append(ToolMessage(content="Error: людина вже відхилила цю дію в цьому інциденті. "
                                            "Не пропонуй її знову; опиши альтернативи.",
                                    tool_call_id=tc["id"], status="error"))
            return None
        try:
            preview = OPS_BY_NAME[name].invoke({**args, "dry_run": True})
        except Exception as e:  # noqa: BLE001
            msgs.append(ToolMessage(content=f"Error: {e}", tool_call_id=tc["id"], status="error"))
            self.log.log_step("executor", step, f"пропозиція {name} відхилена валідацією: {e}",
                              tool_calls=[name])
            return None
        return {"tool": name, "args": args, "preview": json.loads(preview), "step_index": idx, "step": step}

    def _replanner(self, state: PlanExecuteState) -> dict:
        t0 = time.monotonic()
        plan, idx = state["plan"], state["current_step"]
        remaining = plan[idx:]
        approvals = state.get("approvals", [])
        prompt = (
            f"Ціль: {state['goal']}\nЗапит користувача: {state['messages'][0].content}\n"
            f"План:\n" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(plan)) +
            f"\nВиконано кроків: {idx}/{len(plan)}\nРезультати:\n" + "\n".join(state.get("results", [])) +
            f"\nЗалишок плану: {remaining or '(порожній)'}\n"
            f"Рішення людини щодо ризикових дій: {json.dumps(approvals, ensure_ascii=False) if approvals else 'немає'}\n"
            f"Змін плану вже було: {state.get('replans', 0)} з {MAX_REPLANS}."
        )
        hints = dependency_hints(state.get("evidence", []))
        if hints:
            prompt += "\nСигнали з даних (перевірка кодом за правилом RB-101 п.4):\n" + "\n".join(f"- {h}" for h in hints)
        decision, tokens = self._structured(
            self.replanner_llm, [SystemMessage(content=REPLANNER_PROMPT), HumanMessage(content=prompt)]
        )
        out: dict = {"messages": [AIMessage(content=f"Replanner: {decision.action} — {decision.reasoning}")]}
        action = decision.action
        if action == "replan" and (not decision.updated_steps or state.get("replans", 0) >= MAX_REPLANS):
            action = "continue" if remaining else "finish"  # ліміт змін плану або порожній replan
        # ризикові кроки, рішення щодо яких людина ще НЕ приймала (після approve/reject/edit — не форсуємо)
        decided = {a["tool"] for a in approvals}
        pending_risky = [st for st in remaining if any(t in st and t not in decided for t in RISKY_TOOLS)]
        if action == "finish" and pending_risky:
            # інваріант: ризикову дію з плану (взяту з прямого прохання користувача) не пропускаємо мовчки.
            # Рішення про неї приймає ЛЮДИНА в approval-вузлі, а не replanner (спостерігали 2 прогони,
            # де replanner завершував план за крок до rollback).
            action = "continue"
            out["messages"].append(AIMessage(content="Guard: finish скасовано — у плані лишилась ризикова дія, "
                                                     "рішення про неї приймає людина"))
        if action == "replan":
            new_steps = decision.updated_steps[:4]
            # інваріант: replan не може мовчки викинути ризикову дію, яку planner узяв із прямого
            # прохання користувача (спостерігали в прогоні HITL-REJECT: rollback зник з плану)
            kept = [st for st in pending_risky
                    if not any(t in ns for ns in new_steps for t in RISKY_TOOLS if t in st)]
            out.update(plan=plan[:idx] + new_steps + kept, replans=state.get("replans", 0) + 1)
        elif action == "finish" or not remaining:
            out["completed"] = True
            action = "finish"
        self.log.log_step("replanner", {"step": idx, "remaining": remaining},
                          {"llm_action": decision.action, "applied": action,
                           "updated_steps": decision.updated_steps, "reasoning": decision.reasoning},
                          duration_ms=int((time.monotonic() - t0) * 1000), extra={"tokens": tokens})
        return out

    def _reporter(self, state: PlanExecuteState) -> dict:
        t0 = time.monotonic()
        evidence = state.get("evidence", [])
        allowed = [e["source_id"] for e in evidence if e["status"] == "ok"]
        allowed += [f"kb:{s}" for e in evidence for s in e.get("kb_sources", [])]
        allowed = list(dict.fromkeys(allowed))
        approvals = state.get("approvals", [])
        note = {"loop_detected": "Виконання зупинив LoopDetector (повтор того самого виклику).",
                "max_steps": "Вичерпано ліміт кроків — відповідь часткова.",
                "timeout": "Вичерпано бюджет часу — відповідь часткова."}.get(state.get("stop_reason") or "", "")
        prompt = (
            f"Запит: {state['messages'][0].content}\nЦіль: {state['goal']}\n"
            f"Результати кроків:\n" + "\n".join(state.get("results", [])) +
            f"\nРішення людини (HITL): {json.dumps(approvals, ensure_ascii=False) if approvals else 'немає'}\n"
            f"allowed_sources: {json.dumps(allowed, ensure_ascii=False)}\n{note}"
        )
        report, tokens = self._structured(
            self.reporter_llm, [SystemMessage(content=REPORTER_PROMPT), HumanMessage(content=prompt)]
        )
        cited = [s for s in report.cited_sources if s in allowed]
        # id документів, згадані в ТЕКСТІ відповіді, але не повернуті search_knowledge (вигадані посилання)
        kb_docs = {s.split("#")[0][3:] for s in allowed if s.startswith("kb:")}
        text_refs = set(re.findall(r"\b(?:RB-\d{3}|POL-\d{3}|SVC-\d{3}|PM-\d{4}-\d{3})\b",
                                   report.answer + " " + " ".join(report.recommended_actions)))
        unverified_refs = sorted(text_refs - kb_docs)
        dropped = [s for s in report.cited_sources if s not in allowed]
        confidence, conf_details = compute_confidence(report, evidence, state.get("stop_reason"))
        final = {
            "answer": report.answer,
            "confidence": confidence,
            "confidence_details": conf_details,
            "sources": cited or allowed,
            "dropped_sources": dropped,          # те, що модель спробувала «вигадати»
            "unverified_doc_refs": unverified_refs,  # id документів у тексті без підтвердження пошуком
            "findings": [f.model_dump() for f in report.findings],
            "open_questions": report.open_questions,
            "recommended_actions": report.recommended_actions,
            "status": "partial" if state.get("stop_reason") else "success",
        }
        self.log.log_step("reporter", {"allowed_sources": len(allowed)}, final,
                          duration_ms=int((time.monotonic() - t0) * 1000), extra={"tokens": tokens})
        return {"final": final, "completed": True, "messages": [AIMessage(content=report.answer)]}

    # ── маршрутизація ────────────────────────────────────────────────────
    @staticmethod
    def route_after_executor(state: PlanExecuteState) -> Literal["approval", "replanner", "reporter"]:
        if state.get("stop_reason"):
            return "reporter"
        if state.get("pending_action"):
            return "approval"
        if state.get("completed"):
            return "reporter"
        return "replanner"

    @staticmethod
    def route_after_replanner(state: PlanExecuteState) -> Literal["executor", "reporter"]:
        return "reporter" if state.get("completed") else "executor"

    def _build_graph(self) -> StateGraph:
        g = StateGraph(PlanExecuteState)
        g.add_node("planner", self._planner)
        g.add_node("executor", self._executor)
        g.add_node("approval", make_approval_node(lambda *a, **k: self.log.log_step(*a, **k)))
        g.add_node("replanner", self._replanner)
        g.add_node("reporter", self._reporter)
        g.add_edge(START, "planner")
        g.add_edge("planner", "executor")
        g.add_conditional_edges("executor", self.route_after_executor)
        g.add_edge("approval", "replanner")
        g.add_conditional_edges("replanner", self.route_after_replanner)
        g.add_edge("reporter", END)
        return g

    # ── API ──────────────────────────────────────────────────────────────
    @staticmethod
    def config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 80}

    def start_log(self, run_id: str, query: str) -> None:
        self.log = TrajectoryLogger(run_id, query)
        self.guard = RunGuard(max_steps=self.max_iterations, timeout_s=self.timeout_s)
        self.stats = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0}

    def run(self, query: str, thread_id: str | None = None,
            approver: Callable[[dict], dict] | None = None) -> dict:
        """Запустити запит у thread_id. Якщо граф зупинився на interrupt() і передано approver —
        рішення людини береться з approver(payload) і граф продовжується через Command(resume=...).
        Без approver повертається статус waiting_approval (продовжити можна пізніше, навіть з іншого процесу)."""
        thread_id = thread_id or f"run-{uuid.uuid4().hex[:8]}"
        self.start_log(thread_id, query)
        t0 = time.monotonic()
        cfg = self.config(thread_id)
        result = self.app.invoke({"messages": [HumanMessage(content=query)]}, cfg, durability="sync")
        result = self._drive(result, cfg, approver)
        return self._summarize(thread_id, query, result, t0)

    def resume(self, thread_id: str, decision: dict | None = None,
               approver: Callable[[dict], dict] | None = None) -> dict:
        """Продовжити thread після interrupt (decision) або після «падіння» процесу (decision=None)."""
        cfg = self.config(thread_id)
        snapshot = self.app.get_state(cfg)
        query = snapshot.values["messages"][0].content
        self.start_log(f"{thread_id}-resume", query)
        t0 = time.monotonic()
        payload = Command(resume=decision) if decision is not None else None
        result = self.app.invoke(payload, cfg, durability="sync")
        result = self._drive(result, cfg, approver)
        return self._summarize(thread_id, query, result, t0)

    def _drive(self, result: dict, cfg: dict, approver) -> dict:
        while approver and result.get("__interrupt__"):
            payload = result["__interrupt__"][0].value
            self.log.log_step("human", payload, "очікування рішення")
            decision = approver(payload)
            result = self.app.invoke(Command(resume=decision), cfg, durability="sync")
        return result

    def _summarize(self, thread_id: str, query: str, result: dict, t0: float) -> dict:
        interrupted = bool(result.get("__interrupt__"))
        elapsed = int((time.monotonic() - t0) * 1000)
        self.log.meta = {"thread_id": thread_id, "model": MODEL_NAME, **self.stats,
                         "status": "waiting_approval" if interrupted else "done"}
        return {
            "thread_id": thread_id,
            "status": "waiting_approval" if interrupted else "done",
            "interrupt": result["__interrupt__"][0].value if interrupted else None,
            "goal": result.get("goal"),
            "plan": result.get("plan"),
            "current_step": result.get("current_step"),
            "replans": result.get("replans", 0),
            "iterations": result.get("iterations", 0),
            "results": result.get("results", []),
            "tool_calls": [e["source_id"] for e in result.get("evidence", [])],
            "evidence_calls": [{"step": e["step"], "tool": e["tool"], "args": e["args"], "status": e["status"],
                                "kb_sources": e.get("kb_sources"), "rewritten_query": e.get("rewritten_query")}
                               for e in result.get("evidence", [])],
            "approvals": result.get("approvals", []),
            "stop_reason": result.get("stop_reason"),
            "final": result.get("final"),
            "elapsed_ms": elapsed,
            **self.stats,
            "trajectory": self.log.to_dict(),
        }


if __name__ == "__main__":
    import sys

    from hitl import cli_approver

    q = " ".join(sys.argv[1:]) or "Яка error rate у payments-api за останні 15 хвилин?"
    out = PlanExecuteAgent().run(q, approver=cli_approver)
    print(json.dumps({k: out[k] for k in ("thread_id", "plan", "results", "approvals", "final", "elapsed_ms")},
                     ensure_ascii=False, indent=2))
