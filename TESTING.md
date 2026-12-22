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

Повторный полный прогон после изменений (тратит API-кредиты, только с явного разрешения):

```bash
.venv/bin/python -m evals.live.run evaluate --run live-02 --allow-paid
```

## Что проверяется

- Юнит- и интеграционные тесты (`tests/`) на `ScriptedModel`: граф, инструменты, подтверждения,
  целостность версий, откат, поиск, Telegram/API, логи и миграции.
- `evals/deterministic/` — детерминированные рубрики на временной копии фикстурной базы.
- `evals/live/` — live-харнесс.

Определения метрик — в [docs/METRICS.md](docs/METRICS.md), обзор наборов оценки — в
[evals/README.md](evals/README.md).
