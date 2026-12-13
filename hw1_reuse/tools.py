"""Інструменти (tools) для асистента чергового SRE-інженера.

Усі дані — детерміновані mock-и, які імітують невеликий e-commerce кластер:
payments-api, checkout-service, cart-service, inventory-service, auth-service.

Закладений сценарій інциденту (його агент має «розплутати» в складному тест-кейсі):
  * 35 хв тому checkout-service задеплоєно v3.8.0 — новий PaymentsClient SDK,
    HTTP-таймаут до payments-api зменшено з 5000 мс до 800 мс;
  * payments-api сам по собі здоровий (p95 ~180 мс), але p99 ~1250 мс, бо
    його залежність fraud-scoring деградувала ще 50 хв тому;
  * у результаті «хвіст» запитів checkout -> payments впирається в 800 мс,
    checkout віддає 502, error rate checkout зростає з 0.3% до ~12.6%;
  * inventory-service теж деплоївся (2 год тому), але це червоний оселедець.

Кожен tool: Pydantic v2 схема (BaseModel + Field(description) + field_validator),
docstring для LLM, повертає JSON-рядок (LLM краще парсить структуровані дані).
"""

from __future__ import annotations

import json
import time


from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

# ── Довідники ─────────────────────────────────────────────────────────────

# Фіксований «зараз» робить вивід tools повністю відтворюваним між прогонами
NOW_ISO = "2026-12-13T14:00:00Z"

KNOWN_SERVICES = (
    "payments-api",
    "checkout-service",
    "cart-service",
    "inventory-service",
    "auth-service",
)

LOG_LEVELS = ("DEBUG", "INFO", "WARN", "ERROR")

# Імітація мережевої затримки (сек) — щоб latency у trajectory була правдоподібною
_SIMULATED_LATENCY_S = {
    "get_service_metrics": 0.15,
    "search_logs": 0.35,
    "get_recent_deploys": 0.1,
    "check_dependency_health": 0.2,
}


def _validate_service(v: str) -> str:
    """Спільна перевірка імені сервісу: нормалізуємо і звіряємо з каталогом."""
    v = v.strip().lower()
    if not v:
        raise ValueError("Назва сервісу не може бути порожньою")
    if v not in KNOWN_SERVICES:
        raise ValueError(
            f"Невідомий сервіс '{v}'. Доступні сервіси: {', '.join(KNOWN_SERVICES)}"
        )
    return v


# ── Mock-дані ─────────────────────────────────────────────────────────────

# baseline — нормальний стан; incident — стан після початку інциденту
_METRICS = {
    "payments-api": {
        "baseline": {"p95_ms": 180, "p99_ms": 1250, "error_rate_pct": 0.42, "cpu_pct": 41, "rps": 310},
        "incident": None,
    },
    "checkout-service": {
        "baseline": {"p95_ms": 220, "p99_ms": 480, "error_rate_pct": 0.3, "cpu_pct": 35, "rps": 140},
        # інцидент почався 35 хв тому (одразу після деплою v3.8.0)
        "incident": {"started_min_ago": 35, "p95_ms": 805, "p99_ms": 812, "error_rate_pct": 12.6, "cpu_pct": 38, "rps": 140},
    },
    "cart-service": {
        "baseline": {"p95_ms": 95, "p99_ms": 210, "error_rate_pct": 0.1, "cpu_pct": 22, "rps": 420},
        "incident": None,
    },
    "inventory-service": {
        "baseline": {"p95_ms": 140, "p99_ms": 300, "error_rate_pct": 0.2, "cpu_pct": 30, "rps": 260},
        "incident": None,
    },
    "auth-service": {
        "baseline": {"p95_ms": 60, "p99_ms": 120, "error_rate_pct": 0.05, "cpu_pct": 18, "rps": 900},
        "incident": None,
    },
}

_DEPLOYS = {
    "checkout-service": [
        {
            "version": "v3.8.0",
            "minutes_ago": 35,
            "author": "o.marchenko",
            "change_summary": "Міграція на PaymentsClient SDK 2.x; HTTP timeout до payments-api 5000ms -> 800ms; "
                              "retries до payments-api вимкнено (idempotency TODO)",
            "rollback_target": "v3.7.2",
        },
        {
            "version": "v3.7.2",
            "minutes_ago": 60 * 26,
            "author": "i.koval",
            "change_summary": "Фікс локалізації цін у кошику",
            "rollback_target": "v3.7.1",
        },
    ],
    "inventory-service": [
        {
            "version": "v1.22.0",
            "minutes_ago": 120,
            "author": "d.shevchuk",
            "change_summary": "Новий індекс на таблиці stock_reservations",
            "rollback_target": "v1.21.4",
        }
    ],
    "payments-api": [
        {
            "version": "v5.4.1",
            "minutes_ago": 60 * 50,
            "author": "m.bondar",
            "change_summary": "Оновлення сертифікатів до acquirer",
            "rollback_target": "v5.4.0",
        }
    ],
    "cart-service": [],
    "auth-service": [],
}

# Агреговані лог-записи: occurrences — кількість однакових повідомлень за останні 60 хв
_LOGS = {
    "checkout-service": [
        {"minutes_ago": 1, "level": "ERROR", "occurrences": 1032,
         "message": "PaymentsClient: request to payments-api timed out after 800ms (POST /v1/charges)"},
        {"minutes_ago": 1, "level": "ERROR", "occurrences": 1032,
         "message": "Checkout failed: upstream_timeout payments-api -> responding 502 to client"},
        {"minutes_ago": 3, "level": "WARN", "occurrences": 57,
         "message": "Circuit breaker 'payments-api' transitioned CLOSED -> HALF_OPEN"},
        {"minutes_ago": 34, "level": "INFO", "occurrences": 1,
         "message": "Started checkout-service v3.8.0 (PaymentsClient SDK 2.1.0, timeout=800ms, retries=0)"},
        {"minutes_ago": 40, "level": "INFO", "occurrences": 380,
         "message": "Order placed successfully"},
        {"minutes_ago": 5, "level": "DEBUG", "occurrences": 9120,
         "message": "Cart snapshot fetched from cart-service in 41ms"},
    ],
    "payments-api": [
        {"minutes_ago": 2, "level": "WARN", "occurrences": 640,
         "message": "fraud-scoring call slow: 1180ms (threshold 500ms)"},
        {"minutes_ago": 2, "level": "WARN", "occurrences": 1010,
         "message": "Client disconnected before response was sent (client=checkout-service)"},
        {"minutes_ago": 4, "level": "ERROR", "occurrences": 77,
         "message": "Acquirer declined: insufficient_funds"},
        {"minutes_ago": 1, "level": "INFO", "occurrences": 18500,
         "message": "Charge created"},
    ],
    "inventory-service": [
        {"minutes_ago": 119, "level": "INFO", "occurrences": 1,
         "message": "Migration 0142_add_stock_reservations_idx applied in 2.3s"},
        {"minutes_ago": 10, "level": "WARN", "occurrences": 3,
         "message": "Slow query stock_reservations: 310ms"},
    ],
    "cart-service": [
        {"minutes_ago": 7, "level": "WARN", "occurrences": 2,
         "message": "Redis reconnect after 12ms"},
    ],
    "auth-service": [
        {"minutes_ago": 15, "level": "WARN", "occurrences": 44,
         "message": "Invalid JWT signature (expired key id kid-2025-11)"},
    ],
}

_DEPENDENCIES = {
    "checkout-service": [
        {"name": "payments-api", "status": "healthy", "p95_ms": 180, "p99_ms": 1250, "error_rate_pct": 0.42,
         "note": "p99 значно вище за p95 — довгий хвіст латентності"},
        {"name": "cart-service", "status": "healthy", "p95_ms": 95, "p99_ms": 210, "error_rate_pct": 0.1},
        {"name": "inventory-service", "status": "healthy", "p95_ms": 140, "p99_ms": 300, "error_rate_pct": 0.2},
        {"name": "redis-checkout", "status": "healthy", "p95_ms": 2, "p99_ms": 5, "error_rate_pct": 0.0},
    ],
    "payments-api": [
        {"name": "postgres-payments", "status": "healthy", "p95_ms": 8, "p99_ms": 25, "error_rate_pct": 0.0},
        {"name": "fraud-scoring", "status": "degraded", "p95_ms": 1100, "p99_ms": 1900, "error_rate_pct": 0.8,
         "note": "деградація з ~50 хв тому (до деплою checkout)"},
        {"name": "acquirer-gateway", "status": "healthy", "p95_ms": 240, "p99_ms": 600, "error_rate_pct": 0.3},
    ],
    "cart-service": [
        {"name": "redis-cart", "status": "healthy", "p95_ms": 1, "p99_ms": 3, "error_rate_pct": 0.0},
    ],
    "inventory-service": [
        {"name": "postgres-inventory", "status": "healthy", "p95_ms": 12, "p99_ms": 40, "error_rate_pct": 0.0},
    ],
    "auth-service": [
        {"name": "postgres-auth", "status": "healthy", "p95_ms": 4, "p99_ms": 9, "error_rate_pct": 0.0},
    ],
}


# ── 1. get_service_metrics ────────────────────────────────────────────────

class ServiceMetricsInput(BaseModel):
    """Параметри запиту метрик сервісу."""

    model_config = ConfigDict(str_strip_whitespace=True)

    service: str = Field(
        description=f"Ім'я сервісу, одне з: {', '.join(KNOWN_SERVICES)}"
    )
    window_minutes: int = Field(
        default=15,
        description="Вікно агрегації метрик у хвилинах (1-1440). Напр. 15 = останні 15 хвилин.",
    )

    @field_validator("service")
    @classmethod
    def service_known(cls, v: str) -> str:
        return _validate_service(v)

    @field_validator("window_minutes")
    @classmethod
    def window_in_range(cls, v: int) -> int:
        if not 1 <= v <= 1440:
            raise ValueError("window_minutes має бути в діапазоні 1-1440 (максимум 24 години)")
        return v


def compute_metrics(service: str, window_minutes: int) -> dict:
    """Чиста функція розрахунку метрик (окремо від tool — зручно тестувати)."""
    data = _METRICS[service]
    base, inc = data["baseline"], data["incident"]
    if inc is None:
        values = dict(base)
        incident_share = 0.0
    else:
        # частка вікна, що припадає на інцидент; метрики — зважене середнє
        incident_share = min(inc["started_min_ago"], window_minutes) / window_minutes
        values = {}
        for key in base:
            v = base[key] * (1 - incident_share) + inc[key] * incident_share
            values[key] = round(v, 2) if key == "error_rate_pct" else int(round(v))
    return {
        "service": service,
        "window_minutes": window_minutes,
        "as_of": NOW_ISO,
        **values,
        "incident_share_of_window": round(incident_share, 2),
    }


@tool(args_schema=ServiceMetricsInput)
def get_service_metrics(service: str, window_minutes: int = 15) -> str:
    """Отримати ключові метрики сервісу за останні N хвилин: p95/p99 latency (мс),
    error rate (% відповідей 5xx), CPU (%), RPS.

    Використовуй ПЕРШИМ, коли користувач питає про стан, латентність, помилки чи
    навантаження сервісу, або коли треба підтвердити, що інцидент реально є.
    Приклад: "яка error rate у payments-api за 15 хв" ->
    get_service_metrics(service="payments-api", window_minutes=15).
    Повторний виклик з тими самими аргументами поверне ті самі дані.
    """
    time.sleep(_SIMULATED_LATENCY_S["get_service_metrics"])
    return json.dumps(compute_metrics(service, window_minutes), ensure_ascii=False)


# ── 2. search_logs ────────────────────────────────────────────────────────

class SearchLogsInput(BaseModel):
    """Параметри пошуку в логах сервісу."""

    model_config = ConfigDict(str_strip_whitespace=True)

    service: str = Field(description=f"Ім'я сервісу, одне з: {', '.join(KNOWN_SERVICES)}")
    level: str = Field(
        default="WARN",
        description="Мінімальний рівень логів: DEBUG, INFO, WARN або ERROR. "
                    "WARN поверне WARN і ERROR.",
    )
    query: str = Field(
        default="",
        description="Підрядок для пошуку в тексті повідомлення (без regex), до 100 символів. "
                    "Порожній рядок = всі повідомлення.",
    )
    limit: int = Field(default=10, description="Максимум записів у відповіді (1-50).")

    @field_validator("service")
    @classmethod
    def service_known(cls, v: str) -> str:
        return _validate_service(v)

    @field_validator("level")
    @classmethod
    def level_valid(cls, v: str) -> str:
        v = v.strip().upper()
        if v == "WARNING":  # LLM часто пише WARNING — приймаємо як синонім
            v = "WARN"
        if v not in LOG_LEVELS:
            raise ValueError(f"Невідомий рівень логів '{v}'. Допустимі: {', '.join(LOG_LEVELS)}")
        return v

    @field_validator("query")
    @classmethod
    def query_short(cls, v: str) -> str:
        if len(v) > 100:
            raise ValueError("query занадто довгий (максимум 100 символів)")
        return v

    @field_validator("limit")
    @classmethod
    def limit_in_range(cls, v: int) -> int:
        if not 1 <= v <= 50:
            raise ValueError("limit має бути в діапазоні 1-50")
        return v


@tool(args_schema=SearchLogsInput)
def search_logs(service: str, level: str = "WARN", query: str = "", limit: int = 10) -> str:
    """Шукати агреговані лог-повідомлення сервісу за останні 60 хвилин.

    Кожен запис має: minutes_ago, level, message, occurrences (кількість однакових
    повідомлень). Записи відсортовані за occurrences (найчастіші першими).
    Використовуй, щоб знайти КОНКРЕТНУ причину помилок (таймаути, відмови
    залежностей, винятки), коли метрики вже показали проблему.
    Приклад: search_logs(service="checkout-service", level="ERROR").
    """
    time.sleep(_SIMULATED_LATENCY_S["search_logs"])
    min_idx = LOG_LEVELS.index(level)
    entries = [
        e for e in _LOGS.get(service, [])
        if LOG_LEVELS.index(e["level"]) >= min_idx and query.lower() in e["message"].lower()
    ]
    entries.sort(key=lambda e: e["occurrences"], reverse=True)
    return json.dumps(
        {"service": service, "level>=": level, "query": query,
         "total_matches": len(entries), "entries": entries[:limit]},
        ensure_ascii=False,
    )


# ── 3. get_recent_deploys ─────────────────────────────────────────────────

class RecentDeploysInput(BaseModel):
    """Параметри запиту історії деплоїв."""

    model_config = ConfigDict(str_strip_whitespace=True)

    service: str = Field(description=f"Ім'я сервісу, одне з: {', '.join(KNOWN_SERVICES)}")
    hours: int = Field(default=24, description="Скільки годин назад дивитися (1-168).")

    @field_validator("service")
    @classmethod
    def service_known(cls, v: str) -> str:
        return _validate_service(v)

    @field_validator("hours")
    @classmethod
    def hours_in_range(cls, v: int) -> int:
        if not 1 <= v <= 168:
            raise ValueError("hours має бути в діапазоні 1-168 (максимум тиждень)")
        return v


@tool(args_schema=RecentDeploysInput)
def get_recent_deploys(service: str, hours: int = 24) -> str:
    """Отримати список деплоїв сервісу за останні N годин: версія, коли (хв тому),
    автор, опис змін (change_summary) і версія для відкату (rollback_target).

    Використовуй, коли проблема могла початися після релізу: порівняй час деплою
    з часом початку деградації метрик. Приклад:
    get_recent_deploys(service="checkout-service", hours=6).
    """
    time.sleep(_SIMULATED_LATENCY_S["get_recent_deploys"])
    deploys = [d for d in _DEPLOYS.get(service, []) if d["minutes_ago"] <= hours * 60]
    return json.dumps(
        {"service": service, "hours": hours, "as_of": NOW_ISO, "deploys": deploys},
        ensure_ascii=False,
    )


# ── 4. check_dependency_health ────────────────────────────────────────────

class DependencyHealthInput(BaseModel):
    """Параметри перевірки залежностей сервісу."""

    model_config = ConfigDict(str_strip_whitespace=True)

    service: str = Field(
        description=f"Сервіс, залежності якого перевіряємо, одне з: {', '.join(KNOWN_SERVICES)}"
    )

    @field_validator("service")
    @classmethod
    def service_known(cls, v: str) -> str:
        return _validate_service(v)


@tool(args_schema=DependencyHealthInput)
def check_dependency_health(service: str) -> str:
    """Перевірити стан прямих залежностей (downstream) сервісу: інших сервісів,
    БД, кешів. Для кожної: status (healthy/degraded/down), p95/p99 latency, error rate.

    Використовуй, коли помилки сервісу можуть бути спричинені його залежностями
    (таймаути, upstream errors). Залежності типу fraud-scoring чи postgres-*
    не мають власних метрик через інші tools — лише тут.
    Приклад: check_dependency_health(service="checkout-service").
    """
    time.sleep(_SIMULATED_LATENCY_S["check_dependency_health"])
    return json.dumps(
        {"service": service, "as_of": NOW_ISO, "dependencies": _DEPENDENCIES[service]},
        ensure_ascii=False,
    )


ALL_TOOLS = [get_service_metrics, search_logs, get_recent_deploys, check_dependency_health]
