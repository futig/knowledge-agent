# Оценка агента

В `evals/` два независимых набора:

| Каталог | Что внутри | Запуск | Статус |
|---|---|---|---|
| [`deterministic/`](deterministic/README.md) | 3 детерминированные рубрики: Approval Gate, Retrieval Quality, Citation Integrity | `.venv/bin/python -m evals.deterministic.run` | запускается офлайн |
| [`live/`](live/README.md) | Live-харнесс для Task Success Rate и Groundedness через LLM-судью | `.venv/bin/python -m evals.live.run evaluate --run live-01 --allow-paid` | прогон `live-01` выполнен: 4/4, ошибок 0 |

Детерминированный набор не требует сети и API-ключей; live-набор требует настроенный `.env` и
явного `--allow-paid`, потому что тратит API-кредиты.

- Метрики и их определения: [docs/METRICS.md](../docs/METRICS.md)
- Сводка тестов и результаты: [TESTING.md](../TESTING.md)
- Взаимопроверка: [reviews/partner-review-of-our-agent.md](reviews/partner-review-of-our-agent.md)
- Общий фикстурный корпус для обоих наборов: [`fixtures/vault/`](fixtures/vault/)
