# Состояние, хранилище и эксплуатация

## Память диалога и состояние графа

`State` графа (`agent.py`):

- `thread_id` стабилен в пределах диалога, переживает перезапуск и меняется при `/new`.
- `request_id` уникален для задачи; подтверждения и перепланирование сохраняют его же в
  телеметрии.
- `history` — сообщения `HumanMessage`/`AIMessage` с reducer `add_messages`; хранятся
  через `SqliteSaver`.
- `summary` — резюме прошлых реплик. Узел `prepare` сокращает длинную историю
  (`>12` сообщений или `>16000` символов), оставляя последние две пары сообщений и
  резюме (до 2000 символов); при ошибке суммаризации — заглушка «История сокращена…».
- `messages` — рабочий transcript текущего исследования (system, запрос, tool calls и
  результаты); сбрасывается для нового запроса/перепланирования вместе с `evidence`.
- `rounds` — число решений модели; за два раунда до `MAX_TOOL_ROUNDS` добавляется
  системное напоминание завершить исследование; при исчерпании лимита граф сам вызывает
  `finish_answer`.
- `input`, `material`, `proposals`, `review_index`, `decision`, `outcomes`,
  `retrieved_paths`, `replan_count`, `needs_replan`, `review_again`, `completed` —
  состояние текущей задачи.
- Долговременная память: `Store` хранит `preferences` (до 30 по 500 символов) и
  `memory_proposals` (`pending` до подтверждения). `_context` добавляет
  `saved_user_preferences`; `/new` чистит checkpoint-и thread и отклоняет pending
  memory-предложения, но сохранённые предпочтения остаются.

Checkpoints пишутся синхронно (`durability="sync"`) через официальный
`JsonPlusSerializer` с `pickle_fallback=False` и ограниченным allowlist; загрузка
msgpack ограничена безопасными типами LangGraph/LangChain. Pickle не используется.

## Checkpoints и прикладная SQLite

- `state/checkpoints.sqlite3` — checkpoint-и LangGraph (`SqliteSaver`).
- `state/state.sqlite3` — прикладные таблицы `Store`:

| Таблица | Ответственность |
|---|---|
| `sessions` | Соответствие владельца текущему thread ID |
| `materials` | Неизменные исходные материалы и выдача `/source` |
| `proposals` | before/after, SHA-256, источники, Telegram-binding, срок, журнал откатов |
| `renames` | JSON-пакеты переименования: пути, тексты/хэши до/после, обновления ссылок |
| `preferences` | Долговременные предпочтения/правила пользователя |
| `memory_proposals` | Предложения памяти (`add`/`forget`), текст, `preference_id`, статус |

Новые базы не создают таблицы `conversations`/`requests`; история, резюме и исходный
запрос лежат в checkpoints. В старых базах legacy-таблицы остаются для совместимости,
история импортируется в первый новый thread.

### Материалы

Материал (`/ingest` или файл) сохраняется один раз с `material:<uuid>` и именем; модель
читает его постранично через `read_material`, источники цитируются как
`material:ID:Lx-Ly (sha256:...)`. Материалы лежат вне vault, доступны только владельцу,
очищаются retention-политикой; `/source material:ID` возвращает исходник, пока запись
не удалена.

## Миграции и retention

`Store._migrate` ведёт версионированную схему SQLite через `PRAGMA user_version`
(текущая версия 7): миграции 1–5 создают базовые таблицы, renames, preferences и
memory_proposals; миграция 6 добавляет `action`/`preference_id` в `memory_proposals`;
миграция 7 удаляет устаревшие `feedback` и `dialogue_log`. База с более новой версией
отклоняется.

`Store.cleanup(retention_days)` удаляет:

- материалы старше `RETENTION_DAYS` (по умолчанию 30 дней);
- завершённые (`applied`, `rejected`, `expired`, `stale`, `failed`, `rolled_back`)
  предложения старше срока;
- осиротевшие `renames` и завершённые memory-предложения;
- pending/draft/applying и `preferences` не трогаются.

Очистка запускается при старте `Service`, затем периодически в фоновом daemon-потоке с
интервалом `RETENTION_CLEANUP_INTERVAL_SECONDS` (по умолчанию 86400 с; `0` отключает
периодический запуск). При `Service.close()` поток останавливается и ожидается. Ручной
вызов — `Service.cleanup_retention()`; события пишутся в лог как `retention_cleanup`
(и `retention_cleanup_error` с `error_type`). `/new` материалы не удаляет — только
контекст и checkpoint-и.

## Длительные задачи, отмена и лимиты

- `Service.start_job` запускает операцию с моделью в daemon-потоке; одновременно у
  владельца активна только одна задача (`BackgroundJob`).
- `TaskControl` из `runtime.py` передаётся через `contextvars`: событие отмены, дедлайн
  (`REQUEST_TIMEOUT_SECONDS`) и callback прогресса. Узлы `prepare`, `model`, `tools`,
  `replan` проверяют контроль между дорогими шагами.
- `APIModel` проверяет отмену до/после API-вызова и ограничивает `timeout` остатком
  дедлайна.
- При отмене/таймауте выбрасывается `TaskAborted` (`BaseException`), `Service._execute`
  переводит задачу в завершённое состояние, отклоняет незаписанные предложения,
  добавляет в историю причину и возвращает `aborted`.
- Запись файлов не прерывается на середине. `Service.close()` отменяет активные задачи и
  ждёт их завершения до 2 секунд.
- `MAX_TOOL_ROUNDS` ограничивает число решений модели (2–50, по умолчанию 10).
- Лимита суммарных токенов на запрос (`MAX_REQUEST_TOKENS`) и жёсткого обрыва рабочего
  transcript по размеру больше нет: `usage` собирается в `APIModel.usage`
  (`input_tokens`, `output_tokens`, `last_input_tokens`, ...) для логов/телеметрии, но не
  прерывает задачу. Длинная история диалога по-прежнему сокращается суммаризацией в
  `prepare`.

## Наблюдаемость и логи

- `logs.py` пишет структурированный JSON в stderr (`LOG_LEVEL`): `JsonFormatter`
  выводит только безопасные поля (строки обрезаются до 200 символов, не-примитивы
  заменяются именем типа), без текста исключений — только `error_type`.
- `Service._execute` логирует `request_started`, `request_finished`, `request_error`,
  `request_aborted` с `request_id`, длительностью, счётчиками инструментов/токенов и
  статусами без содержимого; фоновые задачи — `job_started`/`job_finished`; также
  `retention_cleanup`, `shutdown_job_timeout`, ошибки Telegram с `error_type`.
- Langfuse опционален (`LANGFUSE_ENABLED`); при включении создаются спаны графа,
  инструментов, решений и доменных событий с тем же `request_id`. При
  `LANGFUSE_CAPTURE_CONTENT=false` содержимое `input`/`output`/`metadata` маскируется
  (`bytes`/`sha256`), структурные ключи вроде `thread_id`, `name`, `role`,
  `langgraph_node` сохраняются.
- SQLite содержит исходные тексты заметок, материалов и предложений даже при
  маскировании Langfuse; каталог состояния создаётся с правами `0700`, CLI использует
  `umask 077`.

## Связанные документы

- [architecture.md](architecture.md)
- [security.md](security.md) — guard'ы, приватность и границы гарантий.
- [editing-and-approval.md](editing-and-approval.md)
- [bot-commands.md](bot-commands.md)
- [prompts-and-output.md](prompts-and-output.md)
