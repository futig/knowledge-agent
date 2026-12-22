# Тестирование и результаты

Проверенная версия: **0.3.0**. Код агента — `b600671`; детерминированный отчёт от 21.12 снят на этом
коммите, live-прогон `live-01` от 22.12 — на коммите `e2be408` (менялись только тесты, рубрики и
документация, `src/` не менялся). Дата проверки: 22 декабря 2026 года.
Окружение: Python 3.12.3, Linux.

## Как запустить юнит-тесты

Из корня репозитория с установленным окружением:

```bash
.venv/bin/python -m pytest -q
```

С покрытием:

```bash
.venv/bin/python -m pytest --cov=knowledge_agent --cov-report=term-missing
```

Результат для версии 0.3.0 (коммит `b600671`): **184 passed**, покрытие **87%**
(2997 инструкций, 375 пропущено).

## Детерминированные рубрики

```bash
.venv/bin/python -m evals.deterministic.run
```

Результат: **3/3 рубрики, 20/20 критериев**:

| Рубрика | Критерии | Итог |
|---|---|---|
| `approval_gate` — запись только после подтверждения | 12/12 | PASS |
| `retrieval_quality` — поиск BM25 | 3/3: `Recall@3 100%`, `MRR@3 100%`, пустые выдачи 3/3 | PASS |
| `citation_integrity` — целостность источников и цитат | 5/5 | PASS |

Отчёты:

- [evals/deterministic/results/2026-12-21-v0.3.0.md](evals/deterministic/results/2026-12-21-v0.3.0.md)
- [evals/deterministic/results/2026-12-21-v0.3.0.json](evals/deterministic/results/2026-12-21-v0.3.0.json)

Устройство рубрик, фикстуры и как добавить свою рубрику — в
[evals/deterministic/README.md](evals/deterministic/README.md).

## Live Eval: Task Success Rate и Groundedness

Live-прогон `live-01` выполнен 22.12.2026 на модели `deepseek/deepseek-v4.1-flash@reasoning_effort=low`
(агент и LLM-судья), 4/4 задач размечено, ошибок запуска 0:

| Метрика | Значение | Числитель / знаменатель |
|---|---|---|
| Task Success Rate | **100.0%** | 4 / 4 |
| Groundedness | **95.1%** | 39 / 41 |

Отчёты: [evals/live/results/live-01/summary.md](evals/live/results/live-01/summary.md) и
[summary.json](evals/live/results/live-01/summary.json). Харнесс и промпты судьи —
в [`evals/live/`](evals/live/README.md).

Офлайн-проверка без API:

```bash
.venv/bin/python -m evals.live.run collect --run live-01 --dry-run
.venv/bin/python -m pytest -q tests/test_live_eval.py
```

Повторный полный прогон после изменений (тратит API-кредиты, только с явного разрешения):

```bash
.venv/bin/python -m evals.live.run evaluate --run live-02 --allow-paid
```

Важно: это малый синтетический набор из 4 задач; результат — baseline, а не доказательство
качества на произвольной базе. Судья недетерминирован, выборку стоит периодически сверять вручную.

## Что проверяется

- Юнит- и интеграционные тесты (`tests/`) на `ScriptedModel`: граф, инструменты, подтверждения,
  целостность версий, откат, поиск, Telegram/API, логи и миграции.
- `evals/deterministic/` — детерминированные рубрики на временной копии фикстурной базы.
- `evals/live/` — live-харнесс и прогон `live-01` для Task Success и Groundedness.

Определения метрик — в [docs/METRICS.md](docs/METRICS.md), обзор наборов оценки — в
[evals/README.md](evals/README.md).

## Другие команды

```bash
.venv/bin/ruff check src tests evals
.venv/bin/ruff format --check src tests evals
make test
make rubric          # синоним: make rubrics — только детерминированные рубрики
make live-dry-run    # dry-run live-задач (LIVE_RUN=live-01 по умолчанию), без сети
make live-report     # пересобрать summary из сохранённых live-кейсов
make live-eval       # collect + judge + report, тратит API-кредиты (--allow-paid)
make check
```

`make live-eval` запускает реальные платные вызовы; без явного разрешения используйте только
`make live-dry-run` и `make live-report`.

## Ограничения

- Юнит-тесты и рубрики проверяют механику и инварианты на `ScriptedModel`, а не качество ответов
  живой LLM.
- `citation_integrity` проверяет структурную сторону цитирования (источник прочитан, диапазон строк
  и SHA-256 совпадают), но не смысловую.
- Фикстурный корпус мал (10 заметок) и предназначен для воспроизводимой регрессии.
- Live-прогон выполнен только на 4 публичных синтетических задачах; LLM-судья недетерминирован,
  нужна периодическая ручная сверка. После изменения кода агента нужно перезапустить тесты и
  рубрики и сохранить новый отчёт с версией и коммитом.
