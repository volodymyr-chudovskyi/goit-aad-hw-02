"""Офлайн-тести графа Plan-and-Execute, HITL і persistence (LLM і база знань замінені заглушками)."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage

import knowledge
import ops_tools
from hitl import normalize_decision
from knowledge import KnowledgeBase, load_chunks, set_knowledge_base
from plan_execute import FinalReport, Finding, Plan, PlanExecuteAgent, ReplanDecision, compute_confidence


# ── Заглушки ──────────────────────────────────────────────────────────────

class FakeLLM:
    """Скриптована LLM: окремі черги для Plan / ReplanDecision / FinalReport і для executor."""

    def __init__(self, plans=(), replans=(), reports=(), exec_msgs=()):
        self.q = {"Plan": list(plans), "ReplanDecision": list(replans), "FinalReport": list(reports)}
        self.exec_msgs = list(exec_msgs)
        self.calls = {"exec": 0, "summary": 0}

    def with_structured_output(self, schema, include_raw=False):
        llm = self

        class _S:
            def invoke(self, _prompt):
                return {"raw": AIMessage(content=""), "parsed": llm.q[schema.__name__].pop(0), "parsing_error": None}
        return _S()

    def bind_tools(self, _tools, **_kw):
        llm = self

        class _E:
            def invoke(self, _msgs):
                llm.calls["exec"] += 1
                return llm.exec_msgs.pop(0)
        return _E()

    def invoke(self, _msgs):  # підсумок кроку без tools
        self.calls["summary"] += 1
        return AIMessage(content="підсумок кроку")


def tc(name, args, i=1):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{i}"}])


def report(*steps, open_q=(), cited=()):
    return FinalReport(answer="відповідь", findings=[Finding(claim=f"факт {s}", evidence_steps=[s]) for s in steps],
                       open_questions=list(open_q), recommended_actions=[], cited_sources=list(cited))


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Окремий журнал змін і чистий mock-кластер для кожного тесту; фейкова база знань."""
    monkeypatch.setattr(ops_tools, "OPS_LOG", tmp_path / "ops.jsonl")
    ops_tools.reset_cluster()
    fake_hits = [{"source_id": "RB-102#Процедура", "title": "RB-102", "distance": 0.3, "text": "rollback..."}]
    set_knowledge_base(KnowledgeBase(query_fn=lambda q, k: fake_hits, grade_fn=lambda q, h: [True] * len(h),
                                     rewrite_fn=lambda q: q))
    yield
    set_knowledge_base(KnowledgeBase())


def make_agent(tmp_path, llm, name="state.db"):
    return PlanExecuteAgent(llm=llm, db_path=str(tmp_path / name))


# ── Plan-and-Execute ──────────────────────────────────────────────────────

def test_planner_executor_replanner_happy_path(tmp_path):
    llm = FakeLLM(
        plans=[Plan(goal="g", steps=["[get_service_metrics] checkout 15 хв", "[search_knowledge] runbook"])],
        replans=[ReplanDecision(action="continue", reasoning="ok"), ReplanDecision(action="finish", reasoning="done")],
        reports=[report(1, 2, cited=["kb:RB-102#Процедура", "вигадане_джерело()"])],
        exec_msgs=[tc("get_service_metrics", {"service": "checkout-service", "window_minutes": 15}),
                   tc("search_knowledge", {"query": "rollback"})],
    )
    out = make_agent(tmp_path, llm).run("чому падає checkout", thread_id="t1")
    assert out["status"] == "done" and out["current_step"] == 2
    assert out["tool_calls"] == ["get_service_metrics(service=checkout-service, window_minutes=15)",
                                 "search_knowledge(query=rollback)"]
    # вигадане джерело відфільтроване кодом, kb-джерело лишилося
    assert out["final"]["sources"] == ["kb:RB-102#Процедура"]
    assert out["final"]["dropped_sources"] == ["вигадане_джерело()"]
    assert out["final"]["confidence"] == 0.9
    # після успішних tools executor не робить другого раунду, а просить підсумок без tools
    assert llm.calls == {"exec": 2, "summary": 2}


def test_replan_replaces_only_remaining_steps(tmp_path):
    llm = FakeLLM(
        plans=[Plan(goal="g", steps=["[check_dependency_health] checkout", "[search_logs] checkout"])],
        replans=[ReplanDecision(action="replan", updated_steps=["[check_dependency_health] payments-api"],
                                reasoning="p99 >> p95"),
                 ReplanDecision(action="finish", reasoning="done")],
        reports=[report(1, 2)],
        exec_msgs=[tc("check_dependency_health", {"service": "checkout-service"}),
                   tc("check_dependency_health", {"service": "payments-api"})],
    )
    out = make_agent(tmp_path, llm).run("q", thread_id="t2")
    assert out["plan"] == ["[check_dependency_health] checkout", "[check_dependency_health] payments-api"]
    assert out["replans"] == 1


def test_tool_validation_error_is_returned_to_llm_and_retried(tmp_path):
    llm = FakeLLM(
        plans=[Plan(goal="g", steps=["[get_service_metrics] 3 доби"])],
        replans=[ReplanDecision(action="finish", reasoning="done")],
        reports=[report(1, open_q=["немає даних за 3 доби"])],
        exec_msgs=[tc("get_service_metrics", {"service": "checkout-service", "window_minutes": 4320}),
                   tc("get_service_metrics", {"service": "checkout-service", "window_minutes": 1440}, 2)],
    )
    out = make_agent(tmp_path, llm).run("q", thread_id="t3")
    assert len(out["tool_calls"]) == 2
    # 1 помилка tool (-0.05) і 1 open question (-0.1): 0.9 - 0.15 = 0.75
    assert out["final"]["confidence"] == 0.75


def test_loop_detector_from_hw1_stops_across_steps(tmp_path):
    same = {"service": "checkout-service", "window_minutes": 5}
    llm = FakeLLM(
        plans=[Plan(goal="g", steps=["m", "m", "m", "m"])],
        replans=[ReplanDecision(action="continue", reasoning="ще раз")] * 2,
        reports=[report(1)],
        exec_msgs=[tc("get_service_metrics", same, i) for i in range(3)],
    )
    out = make_agent(tmp_path, llm).run("моніторь", thread_id="t4")
    assert out["stop_reason"] == "loop_detected"
    assert out["final"]["status"] == "partial" and out["final"]["confidence"] <= 0.5


def test_run_guard_max_steps_from_hw1(tmp_path):
    llm = FakeLLM(
        plans=[Plan(goal="g", steps=[f"[get_service_metrics] {s}" for s in ("a", "b", "c")])],
        replans=[ReplanDecision(action="continue", reasoning="далі")] * 2,
        reports=[report(1, 2)],
        exec_msgs=[tc("get_service_metrics", {"service": s, "window_minutes": 15}, i)
                   for i, s in enumerate(("cart-service", "auth-service", "payments-api"))],
    )
    agent = PlanExecuteAgent(llm=llm, db_path=str(tmp_path / "s.db"), max_iterations=2)
    out = agent.run("q", thread_id="t5")
    assert out["stop_reason"] == "max_steps" and out["iterations"] == 2


# ── HITL ──────────────────────────────────────────────────────────────────

def _rollback_llm(**report_kw):
    return FakeLLM(
        plans=[Plan(goal="g", steps=["[rollback_deployment] checkout на v3.7.2"])],
        replans=[ReplanDecision(action="finish", reasoning="done")],
        reports=[report(1, **report_kw)],
        exec_msgs=[tc("rollback_deployment", {"service": "checkout-service", "target_version": "v3.7.2",
                                               "reason": "502 після v3.8.0"})],
    )


def test_interrupt_stops_before_risky_tool_with_details(tmp_path):
    agent = make_agent(tmp_path, _rollback_llm())
    out = agent.run("відкоти", thread_id="h1")
    assert out["status"] == "waiting_approval"
    assert agent.app.get_state(agent.config("h1")).next == ("approval",)
    payload = out["interrupt"]
    assert payload["tool"] == "rollback_deployment"
    assert payload["dry_run_preview"]["from_version"] == "v3.8.0"
    assert payload["dry_run_preview"]["to_version"] == "v3.7.2"
    assert not ops_tools.OPS_LOG.exists()  # dry-run нічого не пише в журнал змін


def test_approve_executes_tool(tmp_path):
    agent = make_agent(tmp_path, _rollback_llm())
    agent.run("відкоти", thread_id="h2")
    out = agent.resume("h2", {"decision": "approve", "approver": "oncall:test"})
    assert ops_tools.cluster_state()["checkout-service"]["version"] == "v3.7.2"
    entry = json.loads(ops_tools.OPS_LOG.read_text().splitlines()[0])
    assert entry["approved_by"] == "oncall:test"
    assert out["approvals"][0]["executed"] is True


def test_reject_does_not_execute_tool(tmp_path):
    agent = make_agent(tmp_path, _rollback_llm())
    agent.run("відкоти", thread_id="h3")
    out = agent.resume("h3", {"decision": "reject", "reason": "change freeze"})
    assert ops_tools.cluster_state()["checkout-service"]["version"] == "v3.8.0"
    assert not ops_tools.OPS_LOG.exists()
    assert out["approvals"][0] == {**out["approvals"][0], "decision": "reject", "executed": False}
    assert "відхилила" in out["results"][-1]


def test_edit_with_invalid_args_is_not_executed(tmp_path):
    llm = FakeLLM(
        plans=[Plan(goal="g", steps=["[scale_service] checkout"])],
        replans=[ReplanDecision(action="finish", reasoning="done")],
        reports=[report(1)],
        exec_msgs=[tc("scale_service", {"service": "checkout-service", "replicas": 10, "reason": "x2 RPS"})],
    )
    agent = make_agent(tmp_path, llm)
    agent.run("масштабуй", thread_id="h4")
    out = agent.resume("h4", {"decision": "edit", "args": {"replicas": 30}})  # > x3 і > 20
    assert ops_tools.cluster_state()["checkout-service"]["replicas"] == 4
    assert out["approvals"][0]["executed"] is False


def test_rejected_action_is_not_proposed_again(tmp_path):
    proposal = {"service": "checkout-service", "target_version": "v3.7.2", "reason": "r"}
    llm = FakeLLM(
        plans=[Plan(goal="g", steps=["[rollback_deployment] 1", "[rollback_deployment] 2"])],
        replans=[ReplanDecision(action="continue", reasoning="ще"), ReplanDecision(action="finish", reasoning="d")],
        reports=[report(1)],
        exec_msgs=[tc("rollback_deployment", proposal), tc("rollback_deployment", proposal, 2),
                   AIMessage(content="дію вже відхилено")],
    )
    agent = make_agent(tmp_path, llm)
    agent.run("відкоти", thread_id="h5")
    out = agent.resume("h5", {"decision": "reject", "reason": "ні"})
    assert out["status"] == "done" and len(out["approvals"]) == 1  # другого interrupt не було


def test_risky_tool_requires_approved_by():
    with pytest.raises(Exception, match="approved_by"):
        ops_tools.rollback_deployment.invoke({"service": "checkout-service", "target_version": "v3.7.2",
                                              "reason": "r", "dry_run": False})
    with pytest.raises(Exception, match="rollback_target"):
        ops_tools.rollback_deployment.invoke({"service": "checkout-service", "target_version": "v3.6.0", "reason": "r"})


@pytest.mark.parametrize("raw,expected", [("approve", "approve"), ({"decision": "так"}, "approve"),
                                          ({"decision": "lol"}, "reject"), (None, "reject")])
def test_unknown_decision_is_fail_safe_reject(raw, expected):
    assert normalize_decision(raw)["decision"] == expected


# ── Persistence ───────────────────────────────────────────────────────────

def test_state_survives_new_connection_and_resume(tmp_path):
    first = make_agent(tmp_path, _rollback_llm(), name="persist.db")
    first.run("відкоти", thread_id="p1")
    first.conn.close()  # «процес завершився»
    second = make_agent(tmp_path, FakeLLM(replans=[ReplanDecision(action="finish", reasoning="d")],
                                          reports=[report(1)]), name="persist.db")
    snap = second.app.get_state(second.config("p1"))
    assert snap.next == ("approval",) and snap.values["plan"] == ["[rollback_deployment] checkout на v3.7.2"]
    out = second.resume("p1", {"decision": "approve"})
    assert out["status"] == "done" and ops_tools.cluster_state()["checkout-service"]["version"] == "v3.7.2"


def test_threads_are_independent(tmp_path):
    agent = make_agent(tmp_path, _rollback_llm())
    agent.run("відкоти", thread_id="a")
    assert agent.app.get_state(agent.config("b")).values == {}
    assert agent.app.get_state(agent.config("a")).next == ("approval",)


# ── Knowledge base / confidence ───────────────────────────────────────────

def test_knowledge_base_has_enough_documents():
    chunks = load_chunks()
    docs = {c["doc"] for c in chunks}
    assert len(docs) >= 8
    assert all("#" in c["source_id"] for c in chunks)


def test_rag_rewrite_when_grader_rejects_everything():
    calls = []
    kb = KnowledgeBase(
        query_fn=lambda q, k: calls.append(q) or [{"source_id": "RB-106#x", "title": "t", "distance": 0.6, "text": "t"}],
        grade_fn=lambda q, h: [False] * len(h),
        rewrite_fn=lambda q: q + " (rewritten)",
    )
    out = kb.search("kafka lag")
    assert calls == ["kafka lag", "kafka lag (rewritten)"]
    assert out["results"] == [] and out["note"] and out["graded_out"] == 2


def test_distance_threshold_skips_grader():
    kb = KnowledgeBase(query_fn=lambda q, k: [{"source_id": "x#y", "title": "t", "distance": 0.9, "text": "t"}],
                       grade_fn=lambda q, h: pytest.fail("grader не має викликатися"),
                       rewrite_fn=lambda q: q)
    assert kb.search("рецепт борщу")["results"] == []


def test_confidence_is_computed_from_evidence():
    ev = [{"step": 1, "status": "ok"}, {"step": 2, "status": "error"}]
    rep = FinalReport(answer="a", findings=[Finding(claim="c1", evidence_steps=[1]),
                                            Finding(claim="c2", evidence_steps=[2])],
                      open_questions=[], recommended_actions=[], cited_sources=[])
    conf, details = compute_confidence(rep, ev, None)
    assert conf == round(0.3 + 0.6 * 0.5 - 0.05, 2) and details["supported"] == 1
    assert compute_confidence(rep, ev, "max_steps")[0] <= 0.5


def test_chroma_ef_config_has_no_key():
    # ключ не повинен потрапити в конфіг колекції (він зберігається на диск)
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
    import os
    os.environ.setdefault("OPENAI_API_KEY", "test-not-a-key")
    cfg = OpenAIEmbeddingFunction(model_name=knowledge.EMBED_MODEL, api_key_env_var="OPENAI_API_KEY").get_config()
    assert "api_key" not in cfg and cfg["api_key_env_var"] == "OPENAI_API_KEY"


def test_dependency_hints_point_one_level_deeper():
    from hw1_reuse.tools import check_dependency_health
    from plan_execute import dependency_hints
    ev = [{"tool": "check_dependency_health", "status": "ok", "args": {"service": "checkout-service"},
           "output": check_dependency_health.invoke({"service": "checkout-service"})}]
    hints = dependency_hints(ev)
    assert len(hints) == 1 and hints[0].startswith("payments-api")  # p99 1250 >= 3 * p95 180
    ev.append({"tool": "check_dependency_health", "status": "ok", "args": {"service": "payments-api"},
               "output": check_dependency_health.invoke({"service": "payments-api"})})
    # fraud-scoring degraded, але це не сервіс каталогу — глибше перевірити нічим, підказки немає
    assert dependency_hints(ev) == []


def test_replan_cannot_drop_user_requested_risky_step(tmp_path):
    llm = FakeLLM(
        plans=[Plan(goal="g", steps=["[check_dependency_health] checkout", "[rollback_deployment] checkout"])],
        replans=[ReplanDecision(action="replan", updated_steps=["[check_dependency_health] payments-api"],
                                reasoning="глибше")],
        reports=[],
        exec_msgs=[tc("check_dependency_health", {"service": "checkout-service"}),
                   tc("check_dependency_health", {"service": "payments-api"}, 2),
                   tc("rollback_deployment", {"service": "checkout-service", "target_version": "v3.7.2",
                                              "reason": "r"}, 3)],
    )
    llm.q["ReplanDecision"].append(ReplanDecision(action="continue", reasoning="далі"))
    out = make_agent(tmp_path, llm).run("відкоти", thread_id="r1")
    assert out["plan"][-1] == "[rollback_deployment] checkout"
    assert out["status"] == "waiting_approval"


def test_finish_is_overridden_while_risky_step_remains(tmp_path):
    llm = FakeLLM(
        plans=[Plan(goal="g", steps=["[get_recent_deploys] checkout", "[rollback_deployment] checkout"])],
        replans=[ReplanDecision(action="finish", reasoning="досить")],
        reports=[],
        exec_msgs=[tc("get_recent_deploys", {"service": "checkout-service"}),
                   tc("rollback_deployment", {"service": "checkout-service", "target_version": "v3.7.2",
                                              "reason": "r"}, 2)],
    )
    out = make_agent(tmp_path, llm).run("відкоти, якщо винен реліз", thread_id="f1")
    assert out["status"] == "waiting_approval"  # людина все одно вирішує
