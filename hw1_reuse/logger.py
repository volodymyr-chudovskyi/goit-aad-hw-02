"""TrajectoryLogger — покрокове логування виконання агента у JSON для post-mortem."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

MAX_FIELD_LEN = 500  # обрізаємо великі поля, щоб trajectory.json лишався читабельним


def _clip(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= MAX_FIELD_LEN else text[:MAX_FIELD_LEN] + "…[truncated]"


class TrajectoryLogger:
    """Збирає кроки одного запуску (run) агента."""

    def __init__(self, run_id: str, query: str):
        self.run_id = run_id
        self.query = query
        self.steps: list[dict] = []
        self.start_time = time.monotonic()
        self.started_at = datetime.now(tz=timezone.utc).isoformat()
        self.meta: dict = {}

    def log_step(self, node: str, input_data, output_data,
                 tool_calls: list | None = None, duration_ms: int = 0,
                 extra: dict | None = None) -> None:
        """Записати крок. node: agent / tools / guard / finalize."""
        entry = {
            "step_number": len(self.steps) + 1,
            "node": node,
            "input": _clip(input_data),
            "output": _clip(output_data),
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "duration_ms": duration_ms,
            "elapsed_ms": int((time.monotonic() - self.start_time) * 1000),
        }
        if extra:
            entry.update(extra)
        self.steps.append(entry)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "query": self.query,
            "started_at": self.started_at,
            "total_steps": len(self.steps),
            "total_time_ms": int((time.monotonic() - self.start_time) * 1000),
            **self.meta,
            "trajectory": self.steps,
        }

    def save(self, filepath: str | Path) -> None:
        Path(filepath).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )


def save_runs(runs: list[dict], filepath: str | Path) -> None:
    """Зберегти траєкторії кількох запусків в один файл."""
    Path(filepath).write_text(
        json.dumps({"runs": runs}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
