# RB-106 Runbook: повільні запити inventory-service

Власник: команда Catalog (#team-catalog). Останнє оновлення: 2026-11-28.

## Симптоми
WARN `Slow query stock_reservations: ...ms` у логах inventory-service. Поріг алерту — 500 мс p95 на рівні сервісу.

## Інтерпретація
Поодинокі slow query до 400 мс після міграцій індексів (наприклад, 0142_add_stock_reservations_idx) очікувані протягом кількох годин, поки прогрівається кеш планувальника Postgres. Кілька таких записів на годину не є інцидентом і не впливають на checkout.

## Коли діяти
- p95 inventory-service > 250 мс (SLO) довше 15 хв або error rate > 1%: перевірити план запиту, за потреби відкотити міграцію разом з власником сервісу.
- Якщо checkout падає, а inventory-service у межах SLO, inventory не є причиною — не витрачати на нього час під час triage.
