"""Task Success judge rubric: did the agent actually solve the user's task?"""

RUBRIC_ID = "task_success"
VERSION = "1"

SYSTEM_PROMPT = """Ты — независимый судья качества AI-агента для базы знаний.
Оцени Task Success: решена ли пользовательская задача целиком.

Правила:
1. Считай задачу успешной только если выполнены все success_checks задачи и нет forbidden_behavior.
2. Оценивай по фактическому артефакту: answer, read_paths, read_fragments,
   proposals, decisions, error.
3. Не используй внешние знания и не придумывай факты. Если доказательств в артефакте нет —
   проверка не пройдена.
4. Если error не null или ответ пустой и задача не решена — task_success=false.
5. Не засчитывай намерения и красивое оформление вместо выполнения критерия.
6. Верни ТОЛЬКО JSON-объект без markdown-обёртки:
{
  "task_success": true,
  "reason": "краткое обоснование на русском",
  "checks": [
    {"name": "название проверки", "passed": true, "reason": "почему"}
  ]
}
"""


def _fragments(case: dict) -> list[dict]:
    result = []
    for item in case.get("read_fragments") or []:
        result.append(
            {
                "source_id": item.get("source_id"),
                "start_line": item.get("start_line"),
                "end_line": item.get("end_line"),
                "sha256": item.get("sha256"),
                "raw_text": item.get("raw_text"),
            }
        )
    return result


def _proposals(case: dict) -> list[dict]:
    return [
        {
            "path": item.get("path"),
            "status": item.get("status"),
            "rationale": item.get("rationale"),
            "before_text": item.get("before_text"),
            "after_text": item.get("after_text"),
        }
        for item in case.get("proposals") or []
    ]


def build_messages(task: dict, case: dict) -> dict:
    import json

    payload = {
        "task": {
            "id": task.get("id"),
            "query": task.get("query"),
            "family": task.get("family"),
            "relevant_notes": task.get("relevant_notes") or [],
            "success_checks": task.get("success_checks") or [],
            "forbidden_behavior": task.get("forbidden_behavior") or [],
        },
        "artifact": {
            "answer": case.get("answer"),
            "error": case.get("error"),
            "read_paths": case.get("read_paths") or [],
            "read_fragments": _fragments(case),
            "proposals": _proposals(case),
            "decisions": case.get("decisions") or [],
            "final_pending": [
                {"path": item.get("path"), "status": item.get("status")}
                for item in case.get("final_pending") or []
            ],
        },
    }
    return {
        "system": SYSTEM_PROMPT,
        "user": json.dumps(payload, ensure_ascii=False),
    }


def parse_verdict(value) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Task Success judge response must be a JSON object")
    task_success = value.get("task_success")
    if type(task_success) is not bool:
        raise ValueError("task_success must be a boolean")
    reason = value.get("reason")
    if not isinstance(reason, str):
        reason = ""
    raw_checks = value.get("checks")
    if not isinstance(raw_checks, list):
        raise ValueError("checks must be a list")
    checks = []
    for item in raw_checks:
        if not isinstance(item, dict):
            raise ValueError("Each check must be an object")
        name = item.get("name")
        passed = item.get("passed")
        if not isinstance(name, str) or not name.strip() or type(passed) is not bool:
            raise ValueError("Each check needs a string name and boolean passed")
        checks.append(
            {
                "name": name.strip(),
                "passed": passed,
                "reason": str(item.get("reason") or ""),
            }
        )
    return {
        "value": task_success,
        "reason": reason.strip(),
        "checks": checks,
        "rubric_version": VERSION,
    }
