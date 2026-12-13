# Plan-and-Execute агент для triage інцидентів з пам'яттю, RAG і HITL

Домашнє завдання №2 курсу «Autonomous Agent Design» — Володимир Чудовський.
Продовження ДЗ1 ([goit-aad-hw-01](https://github.com/volodymyr-chudovskyi/goit-aad-hw-01)): той самий домен
(асистент чергового SRE), ті самі tools і mock-інцидент, але замість ReAct тепер Plan-and-Execute, persistence
через SqliteSaver, база знань у ChromaDB і підтвердження людиною для дій, що змінюють продакшн.

## 1. Що змінилося порівняно з ДЗ1

У README ДЗ1 я записав три головні помилки ReAct-агента. ДЗ2 будував так, щоб їх закрити:

| Помилка ДЗ1 | Що зроблено в ДЗ2 | Результат (реальні прогони) |
|---|---|---|
| Неповний root cause в TC-003: агент не перевірив залежності payments-api, fraud-scoring лишився непоміченим | runbook RB-101 у базі знань («перевіряй залежності залежності») + replanner + детермінована підказка `dependency_hints()` | fraud-scoring знайдено в 3/3 повторах TC-003 (ReAct: 0/3) |
| Вікно 60 хв, error rate 7.48% замість поточних 12.6% | правило в промпті planner/executor + RB-101 п.1 | 12.6% у відповіді 3/3 (ReAct: 0/3, завжди 7.48%) |
| Вигадані sources, confidence «зі стелі» (0.95 при неповній причині) | sources і confidence рахує КОД з реальних tool calls | 0 вигаданих sources у списку `sources`; але див. розділ 8: id документів у ТЕКСТІ модель усе ще інколи вигадує |

Ціна: P&E на TC-003 робить у середньому 26 викликів LLM і працює 60 с проти 5 викликів і 10.8 с у ReAct.

## 2. Перевикористання коду з ДЗ1

Пакет `hw1_reuse/` — файли з ДЗ1, скопійовані без змін (перевірено `diff`), щоб репозиторій був самодостатнім:

| Файл | Що це | Де використовується в ДЗ2 |
|---|---|---|
| `hw1_reuse/tools.py` | 4 read-only tools з Pydantic v2 схемами (`get_service_metrics`, `search_logs`, `get_recent_deploys`, `check_dependency_health`) і mock-дані інциденту | executor (bind_tools), `ops_tools.py` бере звідти `_DEPLOYS` і `_validate_service` |
| `hw1_reuse/safety.py` | `RunGuard` (max_steps + timeout), `LoopDetector` | executor: ліміт ітерацій плану і детекція повторів між кроками |
| `hw1_reuse/logger.py` | `TrajectoryLogger` | кожен вузол графа пише крок з duration і токенами |
| `hw1_reuse/react_agent.py` | ReAct-агент ДЗ1 (змінено лише імпорти на відносні) | baseline у `run_cases.py` для порівняння |
| `tests/test_hw1_tools.py` | 21 тест tools з ДЗ1 (змінено лише рядок імпорту) | регресія: tools поводяться так само |

## 3. Архітектура

```
START → planner → executor ──(ризикова дія)──→ approval ──→ replanner
                     │  ▲                                     │
                     │  └──────────── continue / replan ──────┤
                     ├──(ліміт / loop)──→ reporter ◀── finish ─┘
                     └──→ replanner                 reporter → END
```

(Mermaid з `app.get_graph().draw_mermaid()`: planner→executor; executor⇢approval|replanner|reporter; approval→replanner;
replanner⇢executor|reporter; reporter→END.)

**State** (`PlanExecuteState`, `plan_execute.py`): `messages`, `goal`, `plan`, `current_step`, `results` (короткі підсумки кроків),
`completed` — поля з умови; плюс `evidence` (кожен реальний tool call з аргументами і статусом — з нього будуються sources),
`approvals` (журнал рішень людини), `pending_action`, `call_signatures` (для LoopDetector між кроками), `iterations`, `replans`,
`stop_reason`, `final`. Списки мають reducer `operator.add`.

**Structured outputs** (усі через `llm.with_structured_output(..., include_raw=True)`, `include_raw` — щоб рахувати токени):
- `Plan(goal, steps: list[str])` — planner, 1-6 кроків у форматі `[tool] опис`;
- `ReplanDecision(action: continue|replan|finish, updated_steps, reasoning)` — replanner;
- `FinalReport(answer, findings[claim, evidence_steps], open_questions, recommended_actions, cited_sources)` — reporter.

**Вузли:**
- **planner** — системний промпт з описом tools і правилами: простий запит = 1 крок без бази знань; питання про процедури = `search_knowledge`;
  розслідування = метрики (вікно 5-15 хв) → runbook → деплої → логи → залежності; ризикова дія — окремим останнім кроком і лише
  якщо користувач просить її виконати (зокрема умовно: «якщо підтвердиться — відкоти»).
- **executor** — виконує ОДИН крок: `ChatOpenAI.bind_tools(4 tools ДЗ1 + search_knowledge + 2 «пропозиції» ризикових дій)`.
  Після успішних tool calls підсумок кроку просить у LLM **без tools** — інакше gpt-4.1-mini «забігала» на наступні кроки
  (в одному з перших прогонів крок 1 викликав метрики, логи і залежності одразу). Другий раунд tools дозволений лише якщо
  перший дав помилку валідації. Якщо крок — ризикова дія, використовується `tool_choice=<tool>`.
- **approval** (`hitl.py`) — HITL через `interrupt()`, див. розділ 5.
- **replanner** — вирішує continue/replan/finish. При replan замінюється лише невиконаний залишок плану
  (`plan[:current_step] + updated_steps`). Ліміт — 3 зміни плану.
- **reporter** — `FinalReport`; потім КОД: фільтрує `cited_sources` до тих, що реально були (`dropped_sources`), шукає в тексті
  id документів, яких search_knowledge не повертав (`unverified_doc_refs`), і рахує confidence.

**Confidence** (`compute_confidence`) — евристика, а не самооцінка моделі:
`0.3 + 0.6 × частка findings, підкріплених успішним кроком − 0.1 × open_questions (до −0.3) − 0.05 × помилки tools (до −0.15)`,
стеля 0.5, якщо спрацював запобіжник. Наприклад TC-004: помилка валідації (4320 хв) і одне відкрите питання → 0.75.

**Запобіжники з ДЗ1:** `RunGuard(max_steps=12 ітерацій executor, timeout=240 с)`, `LoopDetector(3 однакові виклики поспіль)` —
сигнатури зберігаються в state, тож повтор ловиться і між кроками плану, і після відновлення з checkpoint.
`recursion_limit=80`.

**Інваріанти в коді** (додані після конкретних збоїв у прогонах, артефакти в `runs/run2_*`, `runs/run3_*`):
1. replan не може мовчки викинути з плану ризикову дію, яку planner узяв із прохання користувача;
2. replanner не може сказати `finish`, поки в залишку є ризикова дія, щодо якої людина ще не вирішувала — рішення за людиною;
3. якщо людина відхилила дію, повторна пропозиція того самого tool для того самого сервісу автоматично повертається моделі
   як помилка, другого interrupt не буде.

## 4. База знань і Agentic RAG

`knowledge_base/` — 12 markdown-документів, написаних під цей mock-кластер (числа узгоджені з tools: 4 репліки checkout,
p99 payments 1250 мс, rollback_target v3.7.2 тощо):

| id | Документ | Навіщо агенту |
|---|---|---|
| RB-101 | Runbook: checkout повертає 5xx/502 | порядок triage, «вікно 5-15 хв», «перевір залежності залежності» |
| RB-102 | Runbook: rollback | критерії (деплой < 2 год, error rate > 5% 10 хв), dry-run, approval |
| RB-103 | Таймаути клієнтів payments-api | timeout ≥ 3000 мс, retries лише з Idempotency-Key |
| RB-104 | Деградація fraud-scoring | fallback `FRAUD_SCORING_FALLBACK=rules`, «не масштабуй payments-api» |
| RB-105 | Ручне масштабування | формула `ceil(current × factor × 1.25)`, не більше ×3, максимум 20 |
| RB-106 | Повільні запити inventory | чому WARN slow query — хибний слід |
| RB-107 | JWT-попередження після ротації | норма до 0.5% 401 |
| POL-201 | On-call і ескалація | SEV-1..4, таймінги ескалації |
| POL-202 | Зміни в продакшні (approval gate) | що є ризиковою дією, change freeze |
| SVC-001 | Каталог сервісів | власники, baseline реплік, SLO |
| PM-2026-014 | Постмортем: 502 після зміни таймауту | майже наш інцидент, rollback на 38-й хв |
| PM-2026-009 | Постмортем: fraud-scoring | масштабування payments не допомогло |

- **Чанкінг:** по заголовках `## ` → 39 чанків; до кожного додається заголовок і метадані документа.
  `source_id = "<код>#<секція>"`, напр. `RB-102#Процедура`.
- **Embeddings:** OpenAI `text-embedding-3-small` через `OpenAIEmbeddingFunction(api_key_env_var="OPENAI_API_KEY")` — у конфіг
  колекції пишеться лише назва змінної, не ключ (є тест). `chromadb.PersistentClient(path="chroma_db")`, метрика cosine.
- **search_knowledge(query, top_k=3)** — звичайний tool з Pydantic-схемою. Усередині:
  1. поріг косинусної відстані 0.68 (заміряв: релевантні чанки 0.31-0.63, «рецепт борщу»/«погода в Києві» — 0.80-0.85);
  2. LLM-grading кандидатів одним викликом. Порогу виявилось мало: запит про Kafka consumer lag тягнув RB-106 з відстанню ~0.6,
     бо обидва містять слово «runbook»;
  3. якщо нічого не пройшло — один rewrite запиту і повторний пошук; якщо знову порожньо — `note: "не вигадуй процедур"`.
- **Хто вирішує, чи йти в базу:** агент. Planner бачить опис tools і сам ставить або не ставить крок `search_knowledge`;
  docstring tool прямо каже «для процедур/політик/власників, НЕ для живих метрик».

## 5. Ризикові tools і HITL flow

`ops_tools.py`: `rollback_deployment(service, target_version, reason)` і `scale_service(service, replicas, reason)`.
- LLM бачить лише «пропозиції» (`RollbackProposal`, `ScaleProposal`) без службових полів, тобто фізично не може попросити
  виконання без dry-run.
- Справжній tool має `dry_run=True` за замовчуванням; `dry_run=False` без `approved_by` не проходить Pydantic-валідацію
  (другий рубіж, якщо gate хтось обійде). Валідація: rollback лише на `rollback_target` останнього деплою; replicas 1-20 і не
  більше ×3 від поточних.
- Кожне реальне виконання пишеться в `ops_actions.jsonl` — по ньому видно, чи tool виконувався.

Flow:
1. executor отримує від LLM виклик `rollback_deployment(...)`, робить **dry-run** (без побічних ефектів) і кладе в state
   `pending_action` з прев'ю; граф іде у вузол `approval`.
2. `approval` викликає `interrupt({...})`: tool, аргументи, обґрунтування агента, dry-run прев'ю, варіанти approve/reject/edit.
   Стан пишеться в SqliteSaver; `app.get_state(config).next == ('approval',)`.
3. Людина відповідає `app.invoke(Command(resume={"decision": "approve"|"reject"|"edit", "args": {...}, "reason": ...}), config)`.
   Невідома відповідь трактується як reject (fail-safe).
4. approve/edit → виклик справжнього tool з `dry_run=False, approved_by=...`; reject → tool не викликається, в results пишеться
   причина, replanner бачить її в `approvals`.

**Чому interrupt не в executor.** Після resume LangGraph перезапускає вузол з початку. Якби `interrupt()` стояв в executor,
LLM викликалась би вдруге і могла запропонувати інші аргументи, ніж бачила людина. Тому executor лише готує дію, а `approval`
детермінований: до `interrupt()` в ньому немає жодного виклику LLM.

## 6. Persistence

`SqliteSaver(sqlite3.connect("agent_state.db", check_same_thread=False))`, `graph.compile(checkpointer=saver)`,
`invoke(..., durability="sync")` — checkpoint пишеться до переходу до наступного вузла (з асинхронним записом `os._exit`
міг би втратити останній крок). `agent_state.db` закомічено: 40 thread_id, 396 checkpoints (прогони кейсів, HITL, persistence).

## 7. Запуск

```bash
git clone https://github.com/volodymyr-chudovskyi/goit-aad-hw-02.git && cd goit-aad-hw-02
python3.12 -m venv .venv && source .venv/bin/activate     # перевірено на Python 3.12.16
pip install -r requirements.txt
echo "OPENAI_API_KEY=..." > .env

pytest -q                          # 46 тестів, офлайн (LLM і база знань замінені заглушками)
python knowledge.py --rebuild      # індекс ChromaDB (12 документів -> 39 чанків)
python run_cases.py                # 9 кейсів P&E + 5 кейсів ReAct ДЗ1 -> results/*.json
python run_cases.py --only TC-003 --repeat 3   # стабільність TC-003
python persistence_demo.py         # падіння процесу посеред плану -> відновлення -> незалежні thread_id
python hitl_demo.py                # approve / reject / edit
python plan_execute.py "checkout віддає 502, відкоти якщо винен реліз"   # інтерактивно, approve/reject/edit з клавіатури
```

## 8. Результати

Модель `gpt-4.1-mini`, temperature=0. Усі числа — з `results/*.json` фінального прогону.

### 8.1 ReAct (ДЗ1) vs Plan-and-Execute на тих самих запитах

`kw` — групи ключових фактів у відповіді (для TC-003 додав 5-ту групу: «12.6», тобто поточний error rate). ReAct-агента
запускав заново в цьому ж прогоні, код ДЗ1 без змін. Токени ReAct — без finalize (його логер ДЗ1 не рахував).

| Кейс | kw ReAct | kw P&E | conf ReAct | conf P&E | tool calls R/P | LLM calls R/P | input tokens R/P | час, с R/P |
|---|---|---|---|---|---|---|---|---|
| TC-001 simple | 1/1 | 1/1 | 1.0 | 0.9 | 1/1 | 3/5 | 2.5k/7.1k | 3.1/8.9 |
| TC-002 medium | 3/3 | 3/3 | 1.0 | 0.9 | 4/4 | 3/14 | 2.9k/23.2k | 6.0/25.4 |
| TC-003 complex | **3/5** | **5/5** | 0.95 | 0.9 | 4/6 | 5/20 | 6.3k/36.9k | 10.4/41.0 |
| TC-004 validation | 1/1 | **0/1** | 1.0 | 0.75 | 1/2 | 3/6 | 2.5k/9.3k | 4.5/10.4 |
| TC-005 loop | 1/1 | 1/1 | 0.6 | 0.9 | 3/1 | 4/5 | 4.1k/7.2k | 6.1/9.8 |

Повтори TC-003 (`results/repeat_TC-003.json`, 3 прогони кожного агента):

| | групи по прогонах | fraud-scoring знайдено | 12.6% у відповіді | LLM calls (середнє) | час (середнє) |
|---|---|---|---|---|---|
| ReAct | 3, 3, 3 | 0/3 | 0/3 | 5 | 10.8 с |
| P&E | 5, 4, 5 | 3/3 | 3/3 | 26 | 60.1 с |

У 2-му повторі P&E не згадав rollback/v3.7.2 у відповіді (лише «повернути timeout»), тому 4/5.

### 8.2 Agentic RAG: хто вирішує, коли йти в базу (`results/rag_decisions.json`)

| Кейс | Потрібна база? | Tools, які обрав агент | Рішення |
|---|---|---|---|
| TC-001 «error rate payments-api за 15 хв» | ні | get_service_metrics | ок |
| TC-002 порівняння latency + деплої | ні | get_service_metrics ×2, get_recent_deploys ×2 | ок |
| TC-003 розслідування 502 | так + живі дані | metrics, **search_knowledge**, deploys, logs, dependencies ×2 | ок |
| TC-004, TC-005 | ні | get_service_metrics | ок |
| KB-001 «власник payments-api і скільки реплік» | лише база | search_knowledge | ок, «Payments, 6 реплік» |
| KB-002 «умови rollback і change freeze» | лише база | search_knowledge ×2 | ок, 3/3 фактів |
| KB-003 «p95 cart-service і чи в SLO» | обидва | get_service_metrics + search_knowledge | ок, «95 мс < 150 мс» |
| KB-004 «runbook для Kafka consumer lag» | у базі немає | search_knowledge → grading 0 → rewrite → 0 | ок, «runbook відсутній» |

9/9 правильних рішень. На запитах лише про метрики агент жодного разу не пішов у базу. У KB-004 спрацював rewrite.

### 8.3 HITL (`results/hitl_demo.json`, `runs/hitl_demo_stdout.txt`)

| Сценарій | Що запропонував агент | Рішення людини | Журнал змін | Кластер | LLM calls до / після interrupt |
|---|---|---|---|---|---|
| approve | rollback checkout-service v3.8.0 → v3.7.2 | approve | +1 рядок | v3.8.0 → **v3.7.2** | 17 / 2 |
| reject | той самий rollback | reject: «change freeze, SRE lead не підтвердив; Checkout викатить timeout 5000 мс» | без змін | v3.8.0 → v3.8.0 | 17 / 2 |
| edit | scale checkout-service 4 → **12** | edit: replicas=8, «бюджет, решту добере HPA» | +1 рядок | 4 → **8** реплік | 9 / 2 |

Після reject агент не повторював rollback і в рекомендаціях переключився на зміну конфігурації timeout до 5000 мс (з причини,
яку вказала людина). Сценарій edit добре показує, навіщо HITL: за формулою RB-105 для ×2 RPS потрібно `ceil(4×2×1.25)=10`
реплік, а агент запропонував 12 — «максимум ×3» з того самого runbook. Модель сплутала ліміт із розрахунком.

### 8.4 Persistence (`runs/persistence_demo_stdout.txt`, `results/persistence_*.json`)

1. `crash`: TC-003 у `thread_id=persist-001`; після 2-го кроку executor процес вбивається `os._exit(137)`.
2. `resume` (новий процес, pid інший): `get_state` повертає `next=['replanner']`, `current_step=2`, план з 5 кроків і
   результати двох виконаних кроків (6 checkpoints в історії). `invoke(None, config)` продовжує з replanner: виконано ще 1 крок,
   5 викликів LLM. Planner і перші два кроки повторно не викликались.
3. `threads`: `persist-002` з TC-001 має свій стан (1 крок, 6 checkpoints), `persist-001` не змінився (10 checkpoints);
   невідомий thread_id дає порожній стан.

Офлайн це покрито тестами: стан переживає закриття з'єднання і новий `SqliteSaver` на тому самому файлі, interrupt
відновлюється з іншого екземпляра агента.

## 9. Аналіз

**Що дав Plan-and-Execute.** Головне — TC-003. ReAct у 3/3 повторах зупинявся на першій правдоподібній гіпотезі (реліз +
таймаут 800 мс) і брав вікно 60 хв (7.48%). P&E у 3/3 знайшов fraud-scoring і в 3/3 назвав поточні 12.6%. Але заслуга не
лише в архітектурі. У першому фінальному прогоні (`runs/run1_before_dependency_hints/`) P&E теж пропустив fraud-scoring:
replanner мав у промпті правило «p99 >> p95 → перевір глибше», бачив p99=1250 при p95=180 і все одно сказав `continue`, а потім `finish`.
Допомогла детермінована перевірка в коді (`dependency_hints`), яка подає replanner-у факт, а не правило. Після неї в TC-003
з'явився replan (`check_dependency_health payments-api`). Висновок для себе: правило, яке можна перевірити кодом, краще
перевіряти кодом.

**Ціна.** На simple-запиті P&E вдвічі-втричі дорожчий (5 викликів LLM проти 3, 8.9 с проти 3.1 с), на medium — у 4-8 разів
(14 викликів, 23k токенів проти 2.9k). TC-002 найнаочніший: ReAct зробив 4 незалежні виклики паралельно за один крок, а
planner розбив їх на 4 кроки, і кожен коштує executor + summary + replanner. Для «порівняй дві метрики» P&E очевидно
надлишковий. Розумний варіант — роутер: простий запит одразу в ReAct, розслідування в P&E.

**TC-005 (зациклення).** ReAct слухняно повторював ту саму метрику, і його зупинив LoopDetector (`loop_detected`, conf 0.6).
P&E цієї проблеми не мав: planner склав план з одного кроку, і відповідь була «12.6%, вище 1%». Скінченний план сам по собі
захищає від «перевіряй знову і знову». LoopDetector тут не знадобився, але тест на нього між кроками є.

**TC-004 — регресія.** P&E правильно отримав помилку валідації (4320 хв), сам повторив з 1440 і відповів «234 мс за добу». Проте
те, що 3 доби недоступні, потрапило лише в `open_questions`, а не в текст відповіді. Тому keyword-check 0/1. ReAct навпаки:
обмеження 1440 хв пояснив прямо, але значення за добу так і не взяв. Корисніші обидва факти разом. Confidence 0.75 тут чесно нижчий.

**Confidence.** У ДЗ1 модель ставила 1.0 скрізь і 0.95 неповній причині. Тепер 0.75-0.9, і нижчі значення пояснюються
(`confidence_details`: помилки tools, відкриті питання). Але евристика не знає, чого агент НЕ перевірив. У persistence-прогоні
replanner завершив план після 3 з 5 кроків (без логів і залежностей), fraud-scoring не знайдено, а confidence все одно 0.9: усі
сформульовані твердження були підкріплені. Тобто калібрування стало кращим для того, що сказано, але не для повноти.

**Sources.** Список `sources` будується з реальних викликів, тож вигадати джерело в ньому неможливо. У проміжному прогоні
модель процитувала `SVC-001` замість `SVC-001#payments-api`, і код таке відкинув (`dropped_sources`). Але в ТЕКСТІ відповіді модель і далі
вигадує: у TC-001 і TC-002 в рекомендаціях з'явився «runbook RB-001», якого не існує (база в цих кейсах не викликалась),
у HITL-reject в обґрунтуванні rollback стоїть «RB-102#Процедура», хоча пошуку в базі в цьому треді не було. Код це ловить
(`unverified_doc_refs` у 3 з 9 кейсів), але не виправляє. Наступний крок — або вирізати такі посилання, або повертати
reporter-у на переписування.

**Нестабільність при temperature=0.** Це найбільший практичний висновок ДЗ2. Один і той самий HITL-сценарій у трьох
послідовних прогонах поводився по-різному (`runs/run2_*`, `runs/run3_*`):
- replanner замінив залишок плану і разом з ним викинув крок rollback;
- planner не додав rollback, бо прохання умовне («якщо підтвердиться — відкоти»), а replanner вирішив, що «реліз не прямо
  винен, бо fraud-scoring деградував раніше»;
- executor на кроці «scale_service» описав масштабування словами замість виклику tool.
Усі три випадки закрито кодом (інваріанти в розділі 3, `tool_choice`), а не промптом. Промпт допомагав лише частково.
Кожен такий випадок перетворено на офлайн-тест.

**Латентність OpenAI шумить сильніше за складність.** У resume-фазі один виклик replanner тривав 33.4 с (інші 2-6 с), тому
resume з 5 викликами LLM зайняв 44.8 с. Бюджет `TIMEOUT_S=240` це витримує, але для on-call асистента такі хвости помітні.

**Критичні зауваження до власного рішення.**
1. Інваріант «replanner не може завершити, поки є ризикова дія» робить HITL-прохання людини обов'язковим навіть тоді, коли дані
   кажуть, що дія не потрібна. Це свідомий вибір (вирішує людина, а не модель), але кількість approval-запитів зросте.
2. Keyword-check грубий: TC-003 у 2-му повторі отримав 4/5 через відсутність слова «rollback», хоча рекомендація повернути timeout
   по суті теж правильна. А в першій версії мій валідатор sources мав баг з регулярним виразом і зарахував 8/9 у TC-003 (9-те —
   `search_knowledge(query=... checkout-service, top_k=3)`, з якого regex «витягнув» service). Виправлено в `run_cases.py`.
   У `results/comparison.json` лишилось 8/9 з того прогону.
3. Mock-кластер статичний: після approved rollback метрики не змінюються, тому крок «перевірити стабілізацію через 10 хв»
   (RB-102) агент не може осмислено виконати.

## 10. Структура файлів

- `plan_execute.py` — граф, State, Plan/ReplanDecision/FinalReport, planner/executor/replanner/reporter, confidence, `dependency_hints`
- `hitl.py` — вузол approval з `interrupt()`, нормалізація рішень, CLI-approver
- `ops_tools.py` — `rollback_deployment`, `scale_service` (dry_run, approved_by, журнал `ops_actions.jsonl`)
- `knowledge.py` — ChromaDB, чанкінг, `search_knowledge` з grading і rewrite
- `knowledge_base/` — 12 документів
- `hw1_reuse/` — код ДЗ1 (tools, safety, logger, ReAct-агент)
- `cases.py`, `run_cases.py` — кейси і прогін P&E vs ReAct
- `persistence_demo.py`, `hitl_demo.py` — демонстрації
- `tests/` — 46 офлайн-тестів (`runs/pytest_output.txt`)
- `agent_state.db` — SQLite з checkpoint-ами всіх прогонів; `ops_actions.jsonl` — журнал реальних змін mock-кластера
- `results/` — json фінального прогону; `runs/` — stdout демо і артефакти проміжних прогонів зі збоями, описаними вище
