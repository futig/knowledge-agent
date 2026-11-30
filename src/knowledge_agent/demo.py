"""Deterministic offline smoke demo, intentionally not a replacement for an LLM."""

import json


class DemoModel:
    def __init__(self, line3: str = "RAG использует найденные документы.\n"):
        self.line3 = line3
        self.step = 0

    def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        actions = [
            ("search_notes", {"terms": ["RAG"]}),
            ("read_note", {"path": "RAG.md", "start_line": 1}),
            (
                "prepare_patch",
                {
                    "path": "RAG.md",
                    "edits": [
                        {
                            "start_line": 3,
                            "end_line": 3,
                            "expected_text": self.line3,
                            "replacement": self.line3 + "\n## Практика\n\n"
                            "Учебный пример: фиксируйте версии источников.\n",
                        }
                    ],
                    "rationale": "Проверка правки строк и подтверждения в offline demo.",
                    "citations": [{"source_id": "note:RAG.md", "start_line": 1, "end_line": 3}],
                },
            ),
            (
                "finish_answer",
                {
                    "answer": "Найдена заметка RAG. Подготовлено дополнение; "
                    "для записи требуется отдельное подтверждение.",
                    "citations": [{"source_id": "note:RAG.md", "start_line": 1, "end_line": 3}],
                    "insufficient_evidence": False,
                    "clarification": False,
                },
            ),
        ]
        name, args = actions[min(self.step, len(actions) - 1)]
        self.step += 1
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": f"demo-{self.step}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            ],
        }

    def summarize(self, summary: str, turns: list[dict]) -> str:
        return "Пользователь проверяет offline demo."
