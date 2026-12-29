# Документация knowledge-agent

Короткая карта документации. Начните с [architecture.md](architecture.md), чтобы
понять устройство целиком, а затем открывайте нужный раздел.

## Основные документы

- [architecture.md](architecture.md) — верхнеуровневое устройство: поток запроса, роли
  компонентов и карта модулей.
- [agent-graph.md](agent-graph.md) — граф агента в LangGraph: узлы, переходы, условия
  ветвления и диаграмма.
- [security.md](security.md) — единый список guard'ов: доступ, подтверждение, целостность
  версий, файловая безопасность, недоверенные данные, лимиты, приватность и границы
  гарантий.
- [bot-commands.md](bot-commands.md) — команды Telegram-бота, загрузка материалов,
  прогресс, кнопки, Rich Markdown, `/cancel` и `/new`.
- [search.md](search.md) — как устроен поиск: нормализация, стемминг, BM25, бонусы за
  путь/заголовок/фразу, формулы, сниппеты и ограничения.
- [prompts-and-output.md](prompts-and-output.md) — системный промпт, формат ответа,
  `finish_answer`, ревизия черновика, сборка и отправка Rich Markdown.
- [tools.md](tools.md) — инструменты модели: аргументы, ограничения и побочные эффекты.
- [editing-and-approval.md](editing-and-approval.md) — подтверждаемые правки, diff,
  ревизия, откат, переименование/перемещение, восстановление после сбоев.
- [state-and-storage.md](state-and-storage.md) — состояние LangGraph, checkpoints,
  SQLite-таблицы, материалы, память, миграции, retention и логи.
- [metrics.md](metrics.md) — метрики качества и ссылки на наборы оценки.

## Дополнительные материалы

- [README.md](../README.md) — установка, настройки, пользовательское описание команд.
- [TESTING.md](../TESTING.md) — тесты, детерминированные рубрики и live-eval.
- [evals/README.md](../evals/README.md) — обзор наборов оценки.
- `src/knowledge_agent/` — исходный код; карта модулей приведена в
  [architecture.md](architecture.md#модули).
