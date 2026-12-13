"""Код, перевикористаний з ДЗ1 (https://github.com/volodymyr-chudovskyi/goit-aad-hw-01).

* tools.py       — 4 read-only tools (метрики, логи, деплої, залежності) з Pydantic-схемами — БЕЗ змін;
* safety.py      — RunGuard (max_steps/timeout) і LoopDetector — БЕЗ змін;
* logger.py      — TrajectoryLogger — БЕЗ змін;
* react_agent.py — ReAct-агент з ДЗ1 (agent.py), змінено лише імпорти на відносні.
  Використовується як baseline у compare_react_vs_pe.py.
"""
