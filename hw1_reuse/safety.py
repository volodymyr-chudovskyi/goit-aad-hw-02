"""Захисні механізми агента: ліміт кроків, загальний тайм-аут, детекція зациклення."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field

# Значення за замовчуванням (обґрунтування — у README, розділ 3)
DEFAULT_MAX_STEPS = 10        # кроків agent (викликів LLM з tools)
DEFAULT_TIMEOUT_S = 60.0      # загальний бюджет часу на один запит
DEFAULT_MAX_REPEATS = 3       # однаковий tool call N разів поспіль = зациклення


@dataclass
class RunGuard:
    """Бюджет одного запуску агента: max_steps + timeout.

    Тайм-аут кооперативний: перевіряється між вузлами графа (перед кожним
    викликом LLM і після кожного виконання tools). Окремий виклик LLM
    додатково обмежений request-timeout'ом клієнта ChatOpenAI.
    """

    max_steps: int = DEFAULT_MAX_STEPS
    timeout_s: float = DEFAULT_TIMEOUT_S
    started_at: float = field(default_factory=time.monotonic)

    def elapsed_s(self) -> float:
        return time.monotonic() - self.started_at

    def remaining_s(self) -> float:
        return max(0.0, self.timeout_s - self.elapsed_s())

    def is_timed_out(self) -> bool:
        return self.elapsed_s() >= self.timeout_s

    def steps_exhausted(self, step_count: int) -> bool:
        return step_count >= self.max_steps

    def check(self, step_count: int) -> str | None:
        """Повертає причину зупинки ('timeout' / 'max_steps') або None."""
        if self.is_timed_out():
            return "timeout"
        if self.steps_exhausted(step_count):
            return "max_steps"
        return None


class LoopDetector:
    """Детекція зациклення: той самий tool з тими самими аргументами
    max_repeats разів ПОСПІЛЬ (з урахуванням паралельних викликів в одному кроці)."""

    def __init__(self, max_repeats: int = DEFAULT_MAX_REPEATS):
        if max_repeats < 2:
            raise ValueError("max_repeats має бути >= 2")
        self.max_repeats = max_repeats
        self.recent_calls: list[str] = []

    @staticmethod
    def signature(tool_name: str, args: dict) -> str:
        """Стабільний хеш виклику: json з sort_keys, щоб порядок аргументів не впливав."""
        payload = f"{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
        return hashlib.md5(payload.encode()).hexdigest()

    def check(self, tool_name: str, args: dict) -> bool:
        """Зареєструвати виклик. True — якщо виявлено зациклення."""
        self.recent_calls.append(self.signature(tool_name, args))
        if len(self.recent_calls) < self.max_repeats:
            return False
        last_n = self.recent_calls[-self.max_repeats:]
        return len(set(last_n)) == 1

    def reset(self) -> None:
        self.recent_calls.clear()
