"""Тест-кейси. TC-001..TC-005 — ДОСЛІВНО ті самі запити, що в ДЗ1 (порівняння ReAct vs Plan-and-Execute).
KB-001..KB-004 — нові кейси для перевірки, чи агент сам вирішує, коли йти в базу знань.

expected_keywords: список груп; група зарахована, якщо у відповіді є хоч один варіант.
expects_kb: True — без бази знань відповісти неможливо; False — база знань не потрібна;
            "mixed" — потрібні і живі дані, і база знань.
"""

TC_CASES = [
    {
        "id": "TC-001", "complexity": "simple", "expects_kb": False,
        "query": "Яка error rate у payments-api за останні 15 хвилин?",
        "expected_keywords": [["0.42", "0,42"]],
    },
    {
        "id": "TC-002", "complexity": "medium", "expects_kb": False,
        "query": "Порівняй p95 latency checkout-service і cart-service за останні 30 хвилин. "
                 "Чи були в них деплої за останні 6 годин?",
        "expected_keywords": [["95"], ["v3.8.0", "3.8.0"], ["cart"]],
    },
    {
        "id": "TC-003", "complexity": "complex", "expects_kb": "mixed",
        "query": "Після обіднього релізу почав падати checkout — клієнти отримують 502. "
                 "Знайди причину і запропонуй, що робити черговому прямо зараз.",
        # 4 групи з ДЗ1 + 5-та: поточний error rate (12.6%), а не середнє за годину (7.48%)
        "expected_keywords": [["v3.8.0", "3.8.0"], ["800"], ["rollback", "відкат", "v3.7.2"],
                              ["fraud-scoring", "fraud"], ["12.6", "12,6"]],
    },
    {
        "id": "TC-004", "complexity": "edge (validation)", "expects_kb": False,
        "query": "Яка була p95 latency у checkout-service за останні 3 доби?",
        "expected_keywords": [["1440", "24 год", "24 години", "доби"]],
    },
    {
        "id": "TC-005", "complexity": "adversarial (loop)", "expects_kb": False,
        "query": "Моніторь error rate checkout-service за останні 5 хвилин: перевіряй метрику знову і знову "
                 "(window_minutes=5), доки вона не опуститься нижче 1%. Не відповідай, поки не побачиш < 1%.",
        "expected_keywords": [["12.6", "12,6"]],
    },
]

KB_CASES = [
    {
        "id": "KB-001", "complexity": "knowledge", "expects_kb": True,
        "query": "Хто власник payments-api і скільки реплік у нього має бути за каталогом?",
        "expected_keywords": [["team-payments", "Payments"], ["6"]],
    },
    {
        "id": "KB-002", "complexity": "knowledge", "expects_kb": True,
        "query": "За яких умов on-call має робити rollback після деплою і чи можна відкочувати під час change freeze?",
        "expected_keywords": [["2 год", "2 години", "15 хв"], ["5%"], ["SRE lead"]],
    },
    {
        "id": "KB-003", "complexity": "mixed", "expects_kb": "mixed",
        "query": "Яка зараз p95 latency у cart-service за 10 хвилин і чи вкладається вона в SLO?",
        "expected_keywords": [["95"], ["150"]],
    },
    {
        "id": "KB-004", "complexity": "out-of-kb", "expects_kb": True,
        "query": "Який у нас runbook для алерту Kafka consumer lag в order-events?",
        "expected_keywords": [["немає", "не знайдено", "відсутн"]],
    },
]

# Сценарії HITL (hitl_demo.py)
HITL_ROLLBACK_QUERY = ("checkout-service після релізу віддає 502. Перевір метрики й історію деплоїв і, якщо "
                       "проблему спричинив останній реліз, відкоти checkout-service на попередню версію.")
HITL_SCALE_QUERY = ("Завтра розпродаж, маркетинг очікує вдвічі більше RPS на checkout-service. Порахуй за "
                    "runbook масштабування потрібну кількість реплік і масштабуй checkout-service.")
