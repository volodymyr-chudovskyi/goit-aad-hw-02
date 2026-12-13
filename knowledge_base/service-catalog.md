# SVC-001 Каталог сервісів

Останнє оновлення: 2026-12-01.

## checkout-service
Власник: команда Checkout (#team-checkout). Baseline: 4 репліки, SLO доступності 99.9%, SLO p95 < 300 мс. Залежності: payments-api, cart-service, inventory-service, redis-checkout. Критичний для виручки.

## payments-api
Власник: команда Payments (#team-payments). Baseline: 6 реплік, SLO доступності 99.95%, SLO p95 < 250 мс. Залежності: postgres-payments, fraud-scoring (Risk Platform), acquirer-gateway (зовнішній). Критичний для виручки.

## cart-service
Власник: команда Checkout. Baseline: 3 репліки, SLO p95 < 150 мс. Залежність: redis-cart.

## inventory-service
Власник: команда Catalog (#team-catalog). Baseline: 3 репліки, SLO p95 < 250 мс. Залежність: postgres-inventory.

## auth-service
Власник: команда Identity (#team-identity). Baseline: 4 репліки, SLO p95 < 100 мс. Залежність: postgres-auth.
