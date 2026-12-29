# Архитектура knowledge-agent

Краткая карта системы: как Telegram-сообщение превращается в ответ или подтверждаемую
правку. Детали вынесены в отдельные документы, ссылки — по тексту и в конце.

## Назначение и границы

Однопользовательский Telegram-ассистент по локальной Markdown-базе знаний (`vault/`).
Он ищет и читает заметки, отвечает с проверенными источниками, сравнивает новые материалы
с базой и готовит изменения. **Файлы меняются только после подтверждения конкретного diff
в Telegram.** Исходный текст сохраняется для подтверждаемого отката.

- Модель LLM не имеет инструмента записи — только поиск, чтение, подготовку черновиков
  и предложения памяти. Границы доверия и guard'ы — [security.md](security.md).
- Состояние диалога и график задач хранятся в SQLite (`state/`), пользовательские
  заметки — отдельно в `vault/`; подробнее — [state-and-storage.md](state-and-storage.md).
- Один экземпляр процесса на `STATE_DIR`, одна активная фоновая задача на владельца.
- Заметки и материалы уходят выбранному LLM-провайдеру, сообщения и diff — в Telegram;
  приватность и ограничения — [security.md](security.md#логи-телеметрия-и-приватность).

## Поток запроса

```mermaid
flowchart LR
    TG[Telegram] --> UI["TelegramUI<br/>хендлеры, кнопки, прогресс"]
    UI --> S["Service<br/>задачи, thread, отмена, решения"]
    S --> G["LangGraph<br/>prepare → model → tools → review/apply → finalize"]
    G --> LLM["APIModel<br/>LLM, usage, summarize, revise"]
    G --> VAULT["Vault, search, notes<br/>BM25, чтение, wikilinks"]
    G --> PROP["Proposals, rename<br/>diff, SHA-256, откат"]
    G --> STATE["Store + checkpoints<br/>SQLite"]
    S --> OUT["Ответ / diff в Telegram"]
```

Детальная схема узлов и переходов самого LangGraph — в отдельном документе
[agent-graph.md](agent-graph.md).

1. **Telegram-слой** (`telegram_app.py`) проверяет владельца и приватный чат, принимает
   текст, файлы `.md`/`.txt`, команды и callback-кнопки. Долгие операции запускаются в
   фоне через `Service.start_job`, прогресс показывается отдельным сообщением. Подробнее:
   [bot-commands.md](bot-commands.md).
2. **Сервис** (`service.py`) держит блокировки, маршрутизацию `thread_id`, фоновые задачи,
   отмену, привязку кнопок к сообщению и вызовы графа. Одна задача на владельца; пока
   висит неподтверждённый diff, новый запрос блокируется до решения или `/cancel`.
3. **Граф** (`agent.py`, LangGraph) выполняет `prepare → model → tools → review → apply →
   finalize` с ветками `replan` и `interrupt/resume` для подтверждения. Узлы и переходы:
   [agent-graph.md](agent-graph.md); состояние и checkpoints:
   [state-and-storage.md](state-and-storage.md).
4. **Модель** (`llm.py`) получает системный промпт, контекст в JSON и строгие
   OpenAI-схемы инструментов (`tools.py`). В обычном ответе она вызывает `finish_answer`;
   для новой заметки — `prepare_create`, для правки существующей — `prepare_patch`.
   Формат и промпты:
   [prompts-and-output.md](prompts-and-output.md), инструменты: [tools.md](tools.md).
5. **Поиск и чтение** (`vault.py`, `search.py`, `notes.py`) — детерминированный доступ к
   `.md`: лексический BM25-поиск, постраничное чтение, метаданные, wikilinks и валидация
   Markdown. Подробно о поиске: [search.md](search.md).
6. **Черновики и подтверждение** (`proposals.py`, `rename.py`, `storage.py`) — подготовка
   точного diff, проверка SHA-256, ожидание кнопки, запись и откат. Подробно:
   [editing-and-approval.md](editing-and-approval.md).
7. **Финальный ответ** возвращается в Telegram: сообщение прогресса редактируется в
   первый фрагмент ответа, остальное приходит новыми сообщениями; Rich Markdown
   отправляется через Bot API 10.1 с откатом на обычный текст.

## Граф агента

Детальная схема узлов, переходов и условий ветвления LangGraph вынесена в отдельный
документ [agent-graph.md](agent-graph.md), чтобы эта страница оставалась
верхнеуровневой картой сервиса.

## Модули

| Файл | Ответственность |
|---|---|
| `agent.py` | LangGraph, системный промпт, контекст, выполнение и перепланирование, `finish_answer`-формат |
| `tools.py` | Инструменты модели через `@tool`, проверка аргументов и источников |
| `llm.py` | OpenAI-совместимый адаптер, usage, суммаризация, промпт и разбор ревизии |
| `vault.py` | Безопасный доступ к `.md`, атомарная запись, папки, чтение и `search` |
| `search.py` | Нормализация, стемминг ru/en, фразы и BM25 |
| `notes.py` | Frontmatter, теги/алиасы, `[[wikilinks]]`, валидация Markdown |
| `proposals.py` | Правки строк, точные diff, версии, откат, восстановление |
| `rename.py` | Мультифайловый пакет rename/move, переписывание wikilinks, recovery |
| `storage.py` | SQLite: сессии, материалы, предложения, renames, память, миграции, retention |
| `service.py` | Блокировки, thread, фоновые задачи, отмена, запуск/резюм графа, решения |
| `runtime.py` | Кооперативная отмена, дедлайн и события прогресса через `contextvars` |
| `telegram_app.py` | Telegram-хендлеры, авторизация, команды, кнопки, прогресс, Rich Markdown |
| `telemetry.py` | Опциональные Langfuse-спаны и маскирование содержимого |
| `logs.py` | Структурные JSON-логи без содержимого и секретов |
| `config.py`, `models.py`, `cli.py` | Настройки, схемы/ошибки, CLI `run`/`check` |

## Безопасность

Модель не может писать файлы напрямую: запись выполняет только доверенный узел `apply`
после подтверждения. Единый список guard'ов, trust boundaries и ограничений —
в [security.md](security.md).

## Документация

- [README.md](README.md) — индекс документации.
- [agent-graph.md](agent-graph.md) — граф агента (LangGraph).
- [security.md](security.md) — guard'ы и границы гарантий.
- [bot-commands.md](bot-commands.md)
- [search.md](search.md)
- [prompts-and-output.md](prompts-and-output.md)
- [tools.md](tools.md)
- [editing-and-approval.md](editing-and-approval.md)
- [state-and-storage.md](state-and-storage.md)
- [metrics.md](metrics.md)
- [../TESTING.md](../TESTING.md) — тесты и результаты.
