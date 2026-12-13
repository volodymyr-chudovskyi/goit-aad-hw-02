"""ReAct-агент для triage інцидентів у LangGraph.

Граф:
    START -> agent --(tool_calls?)--> tools --(ліміти ок?)--> agent ...
               |                        |
               +--(відповідь/стоп)--> finalize <--(стоп)--+
    finalize -> END

* agent    — LLM (gpt-4.1-mini) з bind_tools; перед викликом перевіряє max_steps/timeout,
             після — прогоняє нові tool_calls через LoopDetector.
* tools    — ToolNode(handle_tool_errors=True): помилки валідації Pydantic
             повертаються LLM як ToolMessage, а не валять граф.
* finalize — structured output (FinalAnswer: answer, confidence, sources, ...).
             При timeout — детермінована часткова відповідь без додаткового виклику LLM.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Annotated, Callable, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (AIMessage, AnyMessage, HumanMessage,
                                     SystemMessage, ToolMessage)
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field, field_validator

from .logger import TrajectoryLogger
from .safety import (DEFAULT_MAX_REPEATS, DEFAULT_MAX_STEPS, DEFAULT_TIMEOUT_S,
                    LoopDetector, RunGuard)
from .tools import ALL_TOOLS

load_dotenv()

MODEL_NAME = os.getenv("AGENT_MODEL", "gpt-4.1-mini")

SYSTEM_PROMPT = """Ти — асистент чергового SRE-інженера (on-call) для triage інцидентів.
Доступні сервіси: payments-api, checkout-service, cart-service, inventory-service, auth-service.

Правила роботи:
1. Відповідай ТІЛЬКИ на основі даних з інструментів. Не вигадуй метрик, версій чи логів.
2. Для простого питання про одну метрику — один виклик get_service_metrics і відповідь.
3. Для розслідування («чому впало», «що сталося») рухайся так: метрики -> деплої ->
   логи помилок -> залежності. Порівнюй час деплою з початком деградації.
4. Незалежні виклики роби паралельно в одному кроці (кілька tool calls одразу).
5. Якщо інструмент повернув помилку валідації — виправ аргументи або поясни користувачу,
   чому запит неможливо виконати (напр. невідомий сервіс). Не повторюй той самий виклик.
6. Повторний виклик з тими ж аргументами дає ті самі дані — не викликай його без потреби.
7. Фінальна відповідь: коротко, з конкретними числами; для інцидентів — root cause,
   докази і рекомендована дія (rollback / mitigation)."""


# ── Структурована відповідь ───────────────────────────────────────────────

class FinalAnswer(BaseModel):
    """Структурована фінальна відповідь агента."""

    answer: str = Field(description="Відповідь користувачу українською, з конкретними числами з tools")
    confidence: float = Field(description="Впевненість у відповіді від 0.0 до 1.0")
    sources: list[str] = Field(
        description="Які виклики tools підтверджують відповідь, у форматі tool_name(arg=value, ...)"
    )
    recommended_actions: list[str] = Field(
        description="Рекомендовані дії для on-call інженера (порожній список, якщо не потрібні)"
    )

    @field_validator("confidence")
    @classmethod
    def clamp_confidence(cls, v: float) -> float:
        # strict json_schema OpenAI не завжди поважає min/max — обрізаємо самі
        return max(0.0, min(1.0, float(v)))


FORMATTER_PROMPT = """Перетвори хід розслідування агента на структуровану відповідь.
Використовуй лише факти з результатів інструментів (TOOL). sources — лише реально виконані виклики.
{stop_note}"""

STOP_NOTES = {
    None: "Агент завершив роботу штатно; його остання репліка — чернетка відповіді.",
    "max_steps": "УВАГА: виконання зупинено через ліміт кроків (max_steps). Відповідь ЧАСТКОВА: "
                 "явно напиши, що розслідування не завершене, що встигли з'ясувати, і постав confidence <= 0.5.",
    "loop_detected": "УВАГА: виконання зупинено детектором зациклення (той самий tool call повторювався). "
                     "Поясни це, дай відповідь на основі вже отриманих даних, confidence <= 0.6.",
}


# ── State ─────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    step_count: int                 # кількість виконаних кроків agent (викликів LLM)
    stop_reason: str | None         # None / max_steps / timeout / loop_detected
    final: dict | None              # FinalAnswer.model_dump() + службові поля


def _transcript(messages: list[AnyMessage], tool_limit: int = 1500) -> str:
    """Текстовий протокол розмови для formatter-а (без системного промпту)."""
    lines = []
    for m in messages:
        if isinstance(m, SystemMessage):
            continue
        if isinstance(m, HumanMessage):
            lines.append(f"USER: {m.content}")
        elif isinstance(m, AIMessage):
            if m.content:
                lines.append(f"AGENT: {m.content}")
            for tc in m.tool_calls:
                lines.append(f"AGENT -> CALL {tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})")
        elif isinstance(m, ToolMessage):
            lines.append(f"TOOL {m.name}: {str(m.content)[:tool_limit]}")
    return "\n".join(lines)


def _fmt_call(tc: dict) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in tc["args"].items())
    return f"{tc['name']}({args})"


# ── Агент ─────────────────────────────────────────────────────────────────

class IncidentTriageAgent:
    """Обгортка над графом: на кожен запуск — свій guard, детектор і логер."""

    def __init__(self, llm=None, formatter: Callable[[str, str], FinalAnswer] | None = None,
                 tools=None):
        self.tools = tools or ALL_TOOLS
        self.llm = llm or ChatOpenAI(model=MODEL_NAME, temperature=0, timeout=30, max_retries=1)
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        self.tool_node = ToolNode(self.tools, handle_tool_errors=True)
        # formatter(system_prompt, transcript) -> FinalAnswer; підміняється в unit-тестах
        self.formatter = formatter or self._llm_formatter

    def _llm_formatter(self, system: str, transcript: str) -> FinalAnswer:
        structured = self.llm.with_structured_output(FinalAnswer)
        return structured.invoke([SystemMessage(content=system), HumanMessage(content=transcript)])

    # Граф будуємо на кожен запуск, бо вузли замикають per-run guard/detector/logger
    def _build_graph(self, guard: RunGuard, detector: LoopDetector, log: TrajectoryLogger):

        def agent_node(state: AgentState) -> dict:
            step = state["step_count"]
            # 1) захисні перевірки ДО виклику LLM
            reason = guard.check(step)
            if reason:
                log.log_step("guard", f"step_count={step}, elapsed={guard.elapsed_s():.1f}s",
                             f"STOP: {reason}", extra={"stop_reason": reason})
                return {"stop_reason": reason}

            t0 = time.monotonic()
            try:
                # Запит до LLM не може тривати довше за залишок бюджету часу
                # (timeout передається в openai client.create як per-request timeout)
                response: AIMessage = self.llm_with_tools.invoke(
                    state["messages"], timeout=max(1.0, guard.remaining_s()))
            except Exception as e:
                if guard.is_timed_out() or "timeout" in type(e).__name__.lower():
                    log.log_step("guard", f"LLM call interrupted: {type(e).__name__}", "STOP: timeout",
                                 duration_ms=int((time.monotonic() - t0) * 1000),
                                 extra={"stop_reason": "timeout"})
                    return {"stop_reason": "timeout"}
                raise
            dur = int((time.monotonic() - t0) * 1000)
            calls = [{"name": tc["name"], "args": tc["args"]} for tc in response.tool_calls]
            usage = getattr(response, "usage_metadata", None) or {}
            log.log_step("agent", state["messages"][-1].content,
                         response.content or "(tool calls only)", calls, dur,
                         extra={"agent_step": step + 1,
                                "tokens": {"in": usage.get("input_tokens"), "out": usage.get("output_tokens")}})

            # 2) детекція зациклення по нових tool calls
            update: dict = {"messages": [response], "step_count": step + 1}
            # Перевірка ПІСЛЯ виклику: перша версія перевіряла тайм-аут лише перед LLM,
            # і виклик, що стартував на 3.5 с при ліміті 4 с, «проскакував» (див. README).
            if guard.is_timed_out():
                log.log_step("guard", f"after LLM, elapsed={guard.elapsed_s():.1f}s", "STOP: timeout",
                             extra={"stop_reason": "timeout"})
                update["stop_reason"] = "timeout"
                return update
            for tc in response.tool_calls:
                if detector.check(tc["name"], tc["args"]):
                    log.log_step("guard", _fmt_call(tc),
                                 f"STOP: loop_detected ({detector.max_repeats} однакові виклики поспіль)",
                                 extra={"stop_reason": "loop_detected"})
                    update["stop_reason"] = "loop_detected"
                    break
            return update

        def tools_node(state: AgentState) -> dict:
            last = state["messages"][-1]
            t0 = time.monotonic()
            result = self.tool_node.invoke({"messages": [last]})
            dur = int((time.monotonic() - t0) * 1000)
            for tm in result["messages"]:
                log.log_step("tools", _fmt_call(next(tc for tc in last.tool_calls if tc["id"] == tm.tool_call_id)),
                             tm.content, duration_ms=dur,
                             extra={"tool_status": getattr(tm, "status", "success")})
            update: dict = {"messages": result["messages"]}
            if guard.is_timed_out():
                log.log_step("guard", f"after tools, elapsed={guard.elapsed_s():.1f}s", "STOP: timeout",
                             extra={"stop_reason": "timeout"})
                update["stop_reason"] = "timeout"
            return update

        def route_after_agent(state: AgentState) -> Literal["tools", "finalize"]:
            if state.get("stop_reason"):
                return "finalize"
            last = state["messages"][-1]
            if isinstance(last, AIMessage) and last.tool_calls:
                return "tools"
            return "finalize"

        def route_after_tools(state: AgentState) -> Literal["agent", "finalize"]:
            return "finalize" if state.get("stop_reason") else "agent"

        def finalize_node(state: AgentState) -> dict:
            reason = state.get("stop_reason")
            tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
            t0 = time.monotonic()
            if reason == "timeout":
                # Бюджет часу вичерпано — ще один виклик LLM його б перевищив.
                last = state["messages"][-1]
                draft = last.content if isinstance(last, AIMessage) and last.content else ""
                fa = FinalAnswer(
                    answer=(f"Перевищено тайм-аут {guard.timeout_s:.0f} с після {state['step_count']} кроків. "
                            f"Розслідування не завершене; зібрано {len(tool_msgs)} результатів інструментів "
                            "(див. sources) — перегляньте їх вручну або повторіть запит із більшим тайм-аутом."
                            + (f" Неперевірена чернетка агента (отримана після дедлайну): {draft}" if draft else "")),
                    confidence=0.1,
                    sources=[f"{m.name}: {str(m.content)[:160]}" for m in tool_msgs],
                    recommended_actions=["Повторити запит з більшим timeout"],
                )
                how = "deterministic"
            else:
                system = FORMATTER_PROMPT.format(stop_note=STOP_NOTES[reason])
                fa = self.formatter(system, _transcript(state["messages"]))
                how = "llm_structured_output"
            dur = int((time.monotonic() - t0) * 1000)
            final = fa.model_dump()
            final["status"] = "success" if reason is None else "partial"
            final["stop_reason"] = reason
            log.log_step("finalize", f"stop_reason={reason}, mode={how}", final, duration_ms=dur)
            return {"final": final}

        g = StateGraph(AgentState)
        g.add_node("agent", agent_node)
        g.add_node("tools", tools_node)
        g.add_node("finalize", finalize_node)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", route_after_agent)
        g.add_conditional_edges("tools", route_after_tools)
        g.add_edge("finalize", END)
        return g.compile()

    def run(self, query: str, *, max_steps: int = DEFAULT_MAX_STEPS,
            timeout_s: float = DEFAULT_TIMEOUT_S, max_repeats: int = DEFAULT_MAX_REPEATS,
            run_id: str | None = None) -> dict:
        """Виконати запит. Повертає final-відповідь + метрики запуску + траєкторію."""
        run_id = run_id or uuid.uuid4().hex[:8]
        guard = RunGuard(max_steps=max_steps, timeout_s=timeout_s)
        detector = LoopDetector(max_repeats=max_repeats)
        log = TrajectoryLogger(run_id, query)
        log.meta = {"model": getattr(self.llm, "model_name", type(self.llm).__name__),
                    "limits": {"max_steps": max_steps, "timeout_s": timeout_s, "max_repeats": max_repeats}}
        app = self._build_graph(guard, detector, log)

        state = app.invoke(
            {"messages": [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=query)],
             "step_count": 0, "stop_reason": None, "final": None},
            # recursion_limit — запобіжник LangGraph на випадок помилки в нашій логіці
            config={"recursion_limit": max_steps * 2 + 6},
        )
        tool_calls = [_fmt_call(tc) for m in state["messages"]
                      if isinstance(m, AIMessage) for tc in m.tool_calls]
        tool_errors = sum(1 for m in state["messages"]
                          if isinstance(m, ToolMessage) and getattr(m, "status", "") == "error")
        log.meta.update({"stop_reason": state.get("stop_reason"), "final": state["final"]})
        return {
            "run_id": run_id,
            "final": state["final"],
            "steps": state["step_count"],
            "tool_calls": tool_calls,
            "tool_errors": tool_errors,
            "stop_reason": state.get("stop_reason"),
            "elapsed_ms": int(guard.elapsed_s() * 1000),
            "trajectory": log.to_dict(),
        }


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Яка error rate у payments-api за останні 15 хвилин?"
    out = IncidentTriageAgent().run(q)
    print(json.dumps({k: out[k] for k in ("final", "steps", "tool_calls", "elapsed_ms")},
                     ensure_ascii=False, indent=2))
