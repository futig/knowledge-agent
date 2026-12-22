# Тестирование и результаты

Проверенная версия: **0.3.0**, коммит `b600671616c44e6b2eb3bd9b5787123cf2ed65d0`.
Дата проверки: 21 декабря 2026 года. Окружение: Python 3.12.3, Linux.

## Как запустить юнит-тесты

Из корня репозитория с установленным окружением:

```bash
.venv/bin/python -m pytest -q
```

С покрытием:

```bash
.venv/bin/python -m pytest --cov=knowledge_agent --cov-report=term-missing
```

Результат для версии 0.3.0 (коммит `b600671`): **176 passed**, покрытие **87%**
(2997 инструкций, 375 пропущено).

## Детерминированные рубрики

```bash
.venv/bin/python -m evals.run
```

Результат: **3/3 рубрики, 20/20 критериев**:

| Рубрика | Критерии | Итог |
|---|---|---|
| `approval_gate` — запись только после подтверждения | 12/12 | PASS |
| `retrieval_quality` — поиск BM25 | 3/3: `Recall@3 100%`, `MRR@3 100%`, пустые выдачи 3/3 | PASS |
| `citation_integrity` — целостность источников и цитат | 5/5 | PASS |

Отчёты:

- [evals/results/2026-12-21-v0.3.0.md](evals/results/2026-12-21-v0.3.0.md)
- [evals/results/2026-12-21-v0.3.0.json](evals/results/2026-12-21-v0.3.0.json)

Устройство рубрик, фикстуры и как добавить свою рубрику — в [evals/README.md](evals/README.md).
Определения метрик — в [docs/METRICS.md](docs/METRICS.md).
