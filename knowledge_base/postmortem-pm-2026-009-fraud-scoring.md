# PM-2026-009 Постмортем: деградація fraud-scoring після оновлення моделі (2026-06-03)

Severity: SEV-2, тривалість 1 год 20 хв. Автор: Risk Platform.

## Що сталося
Нова версія ML-моделі fraud-scoring мала вдвічі більший розмір ознак; p95 fraud-scoring виріс з 120 до 1100 мс. payments-api почав відповідати повільніше на хвості (p99 до 1900 мс), частина мобільних клієнтів з таймаутом 1500 мс отримувала помилки.

## Хронологія mitigation
Інцидент помітили через 25 хв по WARN `fraud-scoring call slow` у логах payments-api. Ще 40 хв пішло на пошук, хто може ввімкнути fallback: прапорець `FRAUD_SCORING_FALLBACK=rules` був задокументований лише у внутрішній wiki Risk Platform. On-call SRE спробував масштабувати payments-api з 6 до 12 реплік — це не допомогло і збільшило чергу до fraud-scoring.

## Action items
- Описати fallback у RB-104 і дати risk-oncall право вмикати його без релізу (зроблено).
- Не масштабувати payments-api при деградації fraud-scoring (додано в RB-104 і RB-105).
