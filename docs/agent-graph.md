# Граф агента (LangGraph)

Подробная карта узлов и переходов графа задач. Верхнеуровневое устройство сервиса —
в [architecture.md](architecture.md).

Граф собран в `Agent.__init__` (`src/knowledge_agent/agent.py`) на LangGraph:
безусловные рёбра заданы через `add_edge`, ветвления — через `add_conditional_edges`
(для `prepare` и `tools` — лямбды, для `apply` — метод `Agent._after_apply`).

```mermaid
flowchart TD
    START([START]) --> PREPARE

    PREPARE["prepare<br/>история, summary, контекст"]
    MODEL["model<br/>LLM + вызов инструментов"]
    TOOLS["tools<br/>исполнение @tool, evidence, черновики"]
    REVIEW["review<br/>interrupt: ожидание решения"]
    APPLY["apply<br/>проверка версий, запись, outcomes"]
    REPLAN["replan<br/>сброс контекста и перечитывание базы"]
    FINALIZE["finalize<br/>итоговый ответ и история"]
    END_NODE([END])

    PREPARE -->|"kind ∈ {rename, rollback}"| REVIEW
    PREPARE -->|"иначе"| MODEL
    MODEL --> TOOLS
    TOOLS -->|"not done: продолжаем исследование"| MODEL
    TOOLS -->|"done и proposals не пуст"| REVIEW
    TOOLS -->|"done и proposals пуст"| FINALIZE
    REVIEW -->|"Command(resume=decision)"| APPLY
    APPLY -->|"review_again (черновик не применён)"| REVIEW
    APPLY -->|"needs_replan, kind=edit и replan_count меньше 2"| REPLAN
    APPLY -->|"есть следующее предложение"| REVIEW
    APPLY -->|"решения получены или лимит replan"| FINALIZE
    REPLAN --> MODEL
    FINALIZE --> END_NODE
```

## Узлы

- `prepare` — обновляет `history`/`summary` (при длинной истории вызывает `summarize`),
  собирает контекст и системный промпт. Для `rename`/`rollback` сразу уходит в `review`
  без вызова модели.
- `model` — вызывает LLM с инструментами; при исчерпании `MAX_TOOL_ROUNDS` сам
  синтезирует `finish_answer` без нового вызова модели.
- `tools` — исполняет tool calls, накапливает `evidence` и ID черновиков; ошибки
  инструментов возвращаются модели как результат; решает, продолжать исследование,
  идти на подтверждение или завершать ответ.
- `review` — `interrupt(payload)` с предложением и diff; при возобновлении
  `Command(resume=decision)` узел перезапускается и передаёт решение в `apply`.
- `apply` — доверенная запись после подтверждения, проверка версий, фиксация `outcomes`,
  обработка `cancel`, восстановление `applying`-записей и перепланирование при конфликте.
- `replan` — перечитывает базу после конфликта (`replan_count < 2`) и заново запускает
  модель с обновлённым контекстом.
- `finalize` — фиксирует исход в истории диалога и формирует итоговый ответ.

## Условия переходов

| Из | Куда | Условие / код |
|---|---|---|
| `prepare` | `review` | `state["kind"] in {"rename", "rollback"}` |
| `prepare` | `model` | иначе |
| `model` | `tools` | всегда (модель вернула tool calls) |
| `tools` | `model` | `not state["done"]` |
| `tools` | `review` | `state["done"]` и `state["proposals"]` не пуст |
| `tools` | `finalize` | `state["done"]` и `state["proposals"]` пуст |
| `review` | `apply` | после `Command(resume=decision)` |
| `apply` | `review` | `state["review_again"]` (черновик не применён, нужно новое подтверждение) |
| `apply` | `replan` | `state["needs_replan"]`, `kind == "edit"`, `replan_count < 2` |
| `apply` | `review` | `review_index < len(proposals)` (следующее предложение) |
| `apply` | `finalize` | решения получены, либо `needs_replan` исчерпал лимит/не edit |
| `replan` | `model` | всегда |
| `finalize` | `END` | всегда |

Mermaid-диаграмма рендерится на GitHub/GitLab и в Markdown-превью VS Code с
поддержкой Mermaid; при необходимости её можно вставить в `mermaid.live`.

## Связанные документы

- [architecture.md](architecture.md) — верхнеуровневое устройство сервиса.
- [editing-and-approval.md](editing-and-approval.md) — `review`/`apply`, ревизии, откат,
  rename и восстановление после сбоев.
- [state-and-storage.md](state-and-storage.md) — состояние графа, checkpoints и SQLite.
- [prompts-and-output.md](prompts-and-output.md) — промпты и формирование ответа.
- [tools.md](tools.md) — инструменты, вызываемые из `tools`.
