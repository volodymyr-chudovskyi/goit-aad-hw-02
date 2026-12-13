# RB-104 Runbook: деградація fraud-scoring

Власник: команда Risk Platform (#risk-platform, on-call через PagerDuty сервіс `risk-oncall`). Останнє оновлення: 2026-07-15.

## Симптоми
- У payments-api WARN `fraud-scoring call slow: ...ms (threshold 500ms)`.
- check_dependency_health(payments-api) показує fraud-scoring зі статусом degraded, p95 > 500 мс.
- p99 payments-api росте до 1-2 с, при цьому p95 майже не змінюється.

## Mitigation
1. Пейджити risk-oncall: fraud-scoring — окремий сервіс, SRE не має прав на його деплой.
2. Якщо деградація триває > 20 хв, risk-oncall вмикає fallback `FRAUD_SCORING_FALLBACK=rules` (правила без ML-моделі, латентність ~40 мс). Fallback погоджує risk-oncall, а не SRE.
3. Масштабування payments-api НЕ допомагає: вузьке місце у fraud-scoring, а додаткові репліки payments лише збільшують навантаження на нього.

## Взаємодія з іншими інцидентами
Деградація fraud-scoring сама по собі зазвичай не дає 5xx у checkout, якщо клієнти дотримуються RB-103 (timeout >= 3000 мс). Але в поєднанні з агресивним таймаутом клієнта це стає причиною 502 (див. PM-2026-014).
