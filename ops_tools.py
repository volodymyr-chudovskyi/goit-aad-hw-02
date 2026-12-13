"""Ризикові (side-effect) tools: rollback_deployment і scale_service.

Обидва змінюють «продакшн» (mock), тому:
* LLM бачить у схемі лише бізнес-параметри (service, target_version / replicas, reason).
  Поля dry_run і approved_by LLM не заповнює — їх виставляє вузол approval (hitl.py).
* dry_run=True (за замовчуванням) — нічого не змінює, повертає прев'ю: що саме зміниться.
* dry_run=False вимагає approved_by (хто з людей підтвердив). Без цього Pydantic-валідація
  падає — другий рубіж захисту на випадок, якщо approval gate хтось обійде.
* Кожне РЕАЛЬНЕ виконання дописується в журнал змін ops_actions.jsonl — по ньому видно,
  чи tool справді виконувався (approve) чи ні (reject).
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.tools import StructuredTool, tool
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hw1_reuse.tools import _DEPLOYS, _validate_service

HERE = Path(__file__).parent
OPS_LOG = Path(os.getenv("OPS_LOG", HERE / "ops_actions.jsonl"))

# Поточний стан кластера (mock). Baseline реплік збігається з каталогом SVC-001 у базі знань.
_CLUSTER = {
    "checkout-service": {"version": "v3.8.0", "replicas": 4},
    "payments-api": {"version": "v5.4.1", "replicas": 6},
    "cart-service": {"version": "v2.3.0", "replicas": 3},
    "inventory-service": {"version": "v1.22.0", "replicas": 3},
    "auth-service": {"version": "v4.0.2", "replicas": 4},
}
MAX_REPLICAS = 20          # квота кластера (RB-105)
MAX_SCALE_FACTOR = 3       # не більше x3 за одну зміну (RB-105)

RISKY_TOOLS = {"rollback_deployment", "scale_service"}


def cluster_state() -> dict:
    return json.loads(json.dumps(_CLUSTER))


def reset_cluster() -> None:
    """Повернути mock-кластер у початковий стан (між демо-сценаріями)."""
    _CLUSTER["checkout-service"].update(version="v3.8.0", replicas=4)
    _CLUSTER["payments-api"].update(version="v5.4.1", replicas=6)


def _journal(entry: dict) -> None:
    entry = {"ts": datetime.now(tz=timezone.utc).isoformat(), **entry}
    with OPS_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


class _RiskyBase(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    reason: str = Field(description="Коротке обґрунтування дії з посиланням на докази (метрики/логи/runbook)")
    dry_run: bool = Field(default=True, description="Службове поле: заповнює approval gate, не LLM")
    approved_by: str | None = Field(default=None, description="Службове поле: хто з людей підтвердив дію")

    @model_validator(mode="after")
    def real_run_needs_approval(self):
        if not self.dry_run and not (self.approved_by or "").strip():
            raise ValueError("Виконання без dry_run потребує approved_by (підтвердження людини)")
        return self


# ── rollback_deployment ───────────────────────────────────────────────────

class RollbackInput(_RiskyBase):
    """Параметри rollback."""

    service: str = Field(description="Сервіс для відкату, напр. checkout-service")
    target_version: str = Field(description="Версія, на яку відкотити (rollback_target з get_recent_deploys)")

    @field_validator("service")
    @classmethod
    def service_known(cls, v: str) -> str:
        return _validate_service(v)

    @model_validator(mode="after")
    def target_is_rollback_target(self):
        # дозволяємо відкат лише на rollback_target ОСТАННЬОГО деплою (RB-102, крок 1)
        deploys = _DEPLOYS.get(self.service, [])
        if not deploys:
            raise ValueError(f"У {self.service} немає деплоїв в історії — відкочувати нічого")
        allowed = deploys[0]["rollback_target"]
        if self.target_version != allowed:
            raise ValueError(
                f"target_version '{self.target_version}' не дозволено: для {self.service} "
                f"rollback_target останнього деплою — {allowed}"
            )
        return self


@tool(args_schema=RollbackInput)
def rollback_deployment(service: str, target_version: str, reason: str,
                        dry_run: bool = True, approved_by: str | None = None) -> str:
    """РИЗИКОВА ДІЯ: відкотити сервіс на попередню версію (rollback_target).
    Перед виконанням система автоматично покаже людині dry-run і попросить підтвердження —
    ти лише пропонуєш дію з обґрунтуванням. Викликай, тільки якщо дані підтверджують,
    що проблему спричинив останній деплой. Приклад:
    rollback_deployment(service="checkout-service", target_version="v3.7.2",
                        reason="error rate 12.6% після деплою v3.8.0, таймаут 800ms")
    """
    current = _CLUSTER[service]["version"]
    if dry_run:
        return json.dumps({
            "dry_run": True, "action": "rollback", "service": service,
            "from_version": current, "to_version": target_version,
            "pods_to_restart": _CLUSTER[service]["replicas"],
            "estimated_duration_s": 90,
        }, ensure_ascii=False)
    _CLUSTER[service]["version"] = target_version
    _journal({"action": "rollback", "service": service, "from": current, "to": target_version,
              "approved_by": approved_by, "reason": reason})
    return json.dumps({"dry_run": False, "status": "rolled_back", "service": service,
                       "from_version": current, "to_version": target_version,
                       "approved_by": approved_by}, ensure_ascii=False)


# ── scale_service ─────────────────────────────────────────────────────────

class ScaleInput(_RiskyBase):
    """Параметри масштабування."""

    service: str = Field(description="Сервіс, напр. checkout-service")
    replicas: int = Field(description=f"Нова кількість реплік (1-{MAX_REPLICAS})")

    @field_validator("service")
    @classmethod
    def service_known(cls, v: str) -> str:
        return _validate_service(v)

    @model_validator(mode="after")
    def replicas_in_limits(self):
        current = _CLUSTER[self.service]["replicas"]
        if not 1 <= self.replicas <= MAX_REPLICAS:
            raise ValueError(f"replicas має бути в діапазоні 1-{MAX_REPLICAS}")
        if self.replicas > current * MAX_SCALE_FACTOR:
            raise ValueError(
                f"Не більше x{MAX_SCALE_FACTOR} за одну зміну: зараз {current}, "
                f"максимум {current * MAX_SCALE_FACTOR}"
            )
        return self


@tool(args_schema=ScaleInput)
def scale_service(service: str, replicas: int, reason: str,
                  dry_run: bool = True, approved_by: str | None = None) -> str:
    """РИЗИКОВА ДІЯ: змінити кількість реплік сервісу. Система покаже людині dry-run
    і попросить підтвердження. Кількість реплік рахуй за runbook масштабування з бази знань.
    Приклад: scale_service(service="checkout-service", replicas=10,
                           reason="очікується x2 RPS на розпродажі, RB-105")
    """
    current = _CLUSTER[service]["replicas"]
    if dry_run:
        return json.dumps({
            "dry_run": True, "action": "scale", "service": service,
            "from_replicas": current, "to_replicas": replicas,
            "delta": replicas - current,
            "approx_extra_cost_usd_per_hour": round(max(0, replicas - current) * 0.19, 2),
        }, ensure_ascii=False)
    _CLUSTER[service]["replicas"] = replicas
    _journal({"action": "scale", "service": service, "from": current, "to": replicas,
              "approved_by": approved_by, "reason": reason})
    return json.dumps({"dry_run": False, "status": "scaled", "service": service,
                       "from_replicas": current, "to_replicas": replicas,
                       "approved_by": approved_by}, ensure_ascii=False)


def expected_replicas(current: int, rps_factor: float) -> int:
    """Формула з RB-105 (для перевірки відповіді агента в демо)."""
    return math.ceil(current * rps_factor * 1.25)


OPS_TOOLS = [rollback_deployment, scale_service]
OPS_BY_NAME = {t.name: t for t in OPS_TOOLS}


# ── LLM-facing «пропозиції» ───────────────────────────────────────────────
# LLM бачить ці схеми замість повних: без dry_run/approved_by, тож модель фізично не може
# попросити «виконати без dry-run». Виклик такої пропозиції ніколи не виконується напряму:
# executor робить dry-run справжнього tool, а approval-вузол чекає на рішення людини.

class RollbackProposal(BaseModel):
    service: str = Field(description="Сервіс для відкату, напр. checkout-service")
    target_version: str = Field(description="Версія для відкату (rollback_target з get_recent_deploys)")
    reason: str = Field(description="Обґрунтування з доказами (метрики/логи/runbook)")


class ScaleProposal(BaseModel):
    service: str = Field(description="Сервіс, напр. checkout-service")
    replicas: int = Field(description=f"Нова кількість реплік (1-{MAX_REPLICAS})")
    reason: str = Field(description="Обґрунтування з розрахунком (runbook масштабування)")


def _never_direct(**_):
    raise RuntimeError("Ризикова дія виконується лише через approval gate")


PROPOSAL_TOOLS = [
    StructuredTool.from_function(func=_never_direct, name=t.name, description=t.description,
                                 args_schema=schema)
    for t, schema in ((rollback_deployment, RollbackProposal), (scale_service, ScaleProposal))
]
