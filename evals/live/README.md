# Live Eval: Task Success Rate и Groundedness

Харнесс готов; первый live-прогон `live-01` выполнен 22.12.2026 на модели
`deepseek/deepseek-v4.1-flash@reasoning_effort=low`. Сеть, API-ключи и платные вызовы
используются только при явном запуске команд с `--allow-paid`.

## Результат live-01

- задач размечено: 4/4 (`final`), ошибок запуска: 0;
- **Task Success Rate: 100.0%** (4/4);
- **Groundedness: 95.1%** (39/41);
- отчёты: [`results/live-01/summary.md`](results/live-01/summary.md),
  [`summary.json`](results/live-01/summary.json), [`manifest.json`](results/live-01/manifest.json).

## Что измеряется

- **Task Success Rate** — доля задач, где выполнены все `success_checks` задачи и нет
  `forbidden_behavior`. Оценивает LLM-судья по артефакту: ответ, прочитанные фрагменты,
  предложения, решения, ошибка запуска.
- **Groundedness** — доля утверждений ответа/предложенных изменений, подтверждённых реально
  прочитанными `read_fragments`. Судья возвращает список атомарных утверждений с `supported` и
  ссылкой на источник/строки; агрегация — сумма подтверждённых / сумма проверенных.

Ошибочный запуск получает `Task Success = false`, `Groundedness = null` (0/0). Пустой знаменатель
означает «не измерено», а не 0% или 100%.

## Состав

| Путь | Назначение |
|---|---|
| `harness.py` | Запуск задачи на временной копии `evals/fixtures/vault`, сбор артефактов и `manifest` |
| `judge.py` | Адаптер OpenAI-совместимого судьи и `score_case` |
| `metrics.py` | Агрегация Task Success Rate и Groundedness |
| `rubrics/task_success.py` | Промпт и валидация вердикта Task Success |
| `rubrics/groundedness.py` | Промпт и валидация вердикта Groundedness |
| `fixtures/tasks.json` | 4 публичные синтетические задачи на `evals/fixtures/vault` |
| `results/` | Появится после запуска: `manifest.json`, `cases/*.json`, `summary.json/md` |

## Команды

Проверить датасет без сети и API:

```bash
.venv/bin/python -m evals.live.run collect --run live-01 --dry-run
```

Запустить всё автоматически (агент + судья + сводка; тратит API-кредиты, только с явного
разрешения владельца):

```bash
.venv/bin/python -m evals.live.run evaluate --run live-01 --allow-paid
```

Отдельно по шагам:

Запустить агента (тратит API-кредиты; только с явного разрешения владельца):

```bash
.venv/bin/python -m evals.live.run collect --run live-01 --allow-paid
```

Оценить собранные кейсы судьёй (тоже тратит API-кредиты):

```bash
.venv/bin/python -m evals.live.run score --run live-01 --allow-paid
# только одна рубрика:
.venv/bin/python -m evals.live.run score --run live-01 --rubric groundedness --allow-paid
```

Пересобрать сводку офлайн:

```bash
.venv/bin/python -m evals.live.run report --run live-01
```

Тесты самого харнесса на `ScriptedModel` без API:

```bash
.venv/bin/python -m pytest -q tests/test_live_eval.py
```

## Что сохраняется

`evals/live/results/<run>/manifest.json` фиксирует версию приложения, commit, модель, хэш промпта,
SHA-256 корпуса и датасета, лимит раундов. `cases/<id>.json` содержит ответ, `read_fragments`,
предложения, решения, хэши дерева и ошибки. После `score`/`report` появляются `summary.json` и
`summary.md`.

## Ограничения

- LLM-судья недетерминирован; перед выводами нужна калибровка по части кейсов и ручная сверка.
- Публичный набор мал (4 синтетические задачи) и нужен как воспроизводимый baseline, а не как
  доказательство качества на произвольной базе.
- Пока харнесс поддерживает действия `none`, `approve`, `reject`; для сложных сценариев (stale,
  revise) его можно расширить.
