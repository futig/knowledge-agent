"""LLM-as-a-judge adapter and scoring helpers for the live rubric suite."""

import json

from .rubrics import groundedness, task_success

RUBRIC_MODULES = {
    task_success.RUBRIC_ID: task_success,
    groundedness.RUBRIC_ID: groundedness,
}


class JudgeError(RuntimeError):
    """Judge response could not be parsed or validated."""


def parse_json_object(text: str) -> dict:
    """Extract one JSON object from a judge response, tolerating code fences."""
    if not isinstance(text, str):
        raise JudgeError("Judge response is not text")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise JudgeError("Judge response is not valid JSON") from None
        try:
            value = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise JudgeError(f"Judge response is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise JudgeError("Judge response must be a JSON object")
    return value


class OpenAIJudge:
    """OpenAI-compatible chat-completions judge. Does not call until used."""

    def __init__(self, *, api_key: str, base_url: str, model: str, timeout: float = 120):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=1,
        )

    def complete_json(self, system: str, user: str) -> dict:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0,
        )
        content = response.choices[0].message.content or ""
        return parse_json_object(content)


def score_case(
    case: dict,
    task: dict,
    judge,
    *,
    rubrics: tuple[str, ...] = ("task_success", "groundedness"),
    existing: dict | None = None,
) -> dict:
    """Score one case with the selected rubrics and return the merged scores."""
    scores = dict(existing or {})
    if case.get("error"):
        if "task_success" in rubrics:
            scores["task_success"] = {
                "value": False,
                "reason": f"Запуск завершился ошибкой: {case['error']}",
                "checks": [],
                "rubric_version": task_success.VERSION,
            }
        if "groundedness" in rubrics:
            scores["groundedness"] = {
                "claims": [],
                "supported": 0,
                "checked": 0,
                "value": None,
                "rubric_version": groundedness.VERSION,
                "reason": "Запуск завершился ошибкой; утверждения не проверялись.",
            }
        return scores

    for rubric_id in rubrics:
        module = RUBRIC_MODULES.get(rubric_id)
        if module is None:
            raise JudgeError(f"Unknown rubric: {rubric_id}")
        messages = module.build_messages(task, case)
        try:
            raw = judge.complete_json(messages["system"], messages["user"])
            parsed = module.parse_verdict(raw)
        except JudgeError:
            raise
        except Exception as exc:  # noqa: BLE001 - wrap judge failures
            raise JudgeError(f"{rubric_id}: {type(exc).__name__}: {exc}") from exc
        if rubric_id == "task_success":
            scores["task_success"] = parsed
        else:
            scores["groundedness"] = parsed
    return scores
