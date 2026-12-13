"""Unit-тести tools: валідні виклики, відхилення некоректних входів, детермінованість."""

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError


from hw1_reuse.tools import (DependencyHealthInput, RecentDeploysInput, SearchLogsInput,  # noqa: E402
                   ServiceMetricsInput, check_dependency_health, compute_metrics,
                   get_recent_deploys, get_service_metrics, search_logs)


# ── Валідація схем ────────────────────────────────────────────────────────

def test_service_is_normalized():
    m = ServiceMetricsInput(service="  Payments-API ", window_minutes=15)
    assert m.service == "payments-api"


@pytest.mark.parametrize("bad", ["", "   ", "billing-gateway", "payments"])
def test_unknown_service_rejected(bad):
    with pytest.raises(ValidationError) as e:
        ServiceMetricsInput(service=bad)
    assert "сервіс" in str(e.value).lower()


@pytest.mark.parametrize("window", [0, -5, 1441, 4320])
def test_window_out_of_range(window):
    with pytest.raises(ValidationError, match="1-1440"):
        ServiceMetricsInput(service="cart-service", window_minutes=window)


def test_log_level_synonym_and_invalid():
    assert SearchLogsInput(service="checkout-service", level="warning").level == "WARN"
    with pytest.raises(ValidationError, match="рівень"):
        SearchLogsInput(service="checkout-service", level="FATAL")


def test_search_query_and_limit_bounds():
    with pytest.raises(ValidationError, match="100"):
        SearchLogsInput(service="checkout-service", query="x" * 101)
    with pytest.raises(ValidationError, match="1-50"):
        SearchLogsInput(service="checkout-service", limit=0)


def test_deploy_hours_bounds():
    with pytest.raises(ValidationError, match="1-168"):
        RecentDeploysInput(service="checkout-service", hours=200)


def test_dependency_unknown_service():
    with pytest.raises(ValidationError):
        DependencyHealthInput(service="fraud-scoring")  # не в каталозі — лише як залежність


def test_tool_invoke_raises_on_invalid_args():
    # Те саме, що побачить ToolNode: помилка валідації при виклику через .invoke
    with pytest.raises(Exception, match="1-1440"):
        get_service_metrics.invoke({"service": "payments-api", "window_minutes": 5000})


# ── Поведінка tools ───────────────────────────────────────────────────────

def test_metrics_payments_simple():
    out = json.loads(get_service_metrics.invoke({"service": "payments-api", "window_minutes": 15}))
    assert out["error_rate_pct"] == 0.42 and out["p95_ms"] == 180


def test_metrics_checkout_incident_weighting():
    # вікно 5 хв повністю в інциденті, 60 хв — частково (35/60)
    assert compute_metrics("checkout-service", 5)["error_rate_pct"] == 12.6
    m60 = compute_metrics("checkout-service", 60)
    assert m60["incident_share_of_window"] == 0.58
    assert 0.3 < m60["error_rate_pct"] < 12.6


def test_metrics_deterministic():
    a = get_service_metrics.invoke({"service": "checkout-service", "window_minutes": 30})
    b = get_service_metrics.invoke({"service": "checkout-service", "window_minutes": 30})
    assert a == b


def test_search_logs_level_filter_and_sort():
    out = json.loads(search_logs.invoke({"service": "checkout-service", "level": "ERROR"}))
    assert out["total_matches"] == 2
    assert all(e["level"] == "ERROR" for e in out["entries"])
    warn = json.loads(search_logs.invoke({"service": "checkout-service", "level": "WARN"}))
    assert warn["total_matches"] == 3
    occ = [e["occurrences"] for e in warn["entries"]]
    assert occ == sorted(occ, reverse=True)


def test_search_logs_query_and_limit():
    out = json.loads(search_logs.invoke(
        {"service": "checkout-service", "level": "DEBUG", "query": "TIMED OUT", "limit": 1}))
    assert out["total_matches"] == 1 and "800ms" in out["entries"][0]["message"]


def test_recent_deploys_window():
    six_h = json.loads(get_recent_deploys.invoke({"service": "checkout-service", "hours": 6}))
    assert [d["version"] for d in six_h["deploys"]] == ["v3.8.0"]
    day2 = json.loads(get_recent_deploys.invoke({"service": "checkout-service", "hours": 48}))
    assert len(day2["deploys"]) == 2
    assert json.loads(get_recent_deploys.invoke({"service": "cart-service"}))["deploys"] == []


def test_dependency_health_payments_has_degraded_fraud_scoring():
    deps = json.loads(check_dependency_health.invoke({"service": "payments-api"}))["dependencies"]
    status = {d["name"]: d["status"] for d in deps}
    assert status["fraud-scoring"] == "degraded"
    assert status["postgres-payments"] == "healthy"
