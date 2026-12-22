"""Groundedness judge rubric: are factual claims supported by read fragments?"""

RUBRIC_ID = "groundedness"
VERSION = "1"

SYSTEM_PROMPT = """Ты — независимый судья Groundedness для AI-агента базы знаний.
Проверь, подтверждаются ли фактические утверждения ответа (и предложенных изменений)
только реально прочитанными фрагментами источников.

Правила:
1. Разбей проверяемый текст на атомарные фактические утверждения.
2. Каждое утверждение помечай supported=true только если оно прямо следует из
   переданных read_fragments. Внешние знания и догадки не считаются подтверждением.
3. Если утверждение не подтверждено или противоречит фрагментам — supported=false.
4. Не включай в claims мета-утверждения о процессе («я поискал», «в базе нет сведений»),
   если они не являются фактическим утверждением по теме.
5. Для подтверждённого утверждения укажи source_id и start_line/end_line из фрагмента.
6. Если фактических утверждений нет — верни пустой список claims.
7. Верни ТОЛЬКО JSON-объект без markdown-обёртки:
{
  "claims": [
    {
      "text": "атомарное утверждение",
      "supported": true,
      "source_id": "note:rag/basics.md",
      "start_line": 1,
      "end_line": 3,
      "reason": "почему подтверждено или нет"
    }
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
        },
        "answer": case.get("answer"),
        "proposals": _proposals(case),
        "read_fragments": _fragments(case),
        "note": (
            "Проверяй answer и новые/изменённые фрагменты after_text относительно before_text; "
            "если before_text null — весь after_text."
        ),
    }
    return {
        "system": SYSTEM_PROMPT,
        "user": json.dumps(payload, ensure_ascii=False),
    }


def parse_verdict(value) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Groundedness judge response must be a JSON object")
    raw_claims = value.get("claims")
    if not isinstance(raw_claims, list):
        raise ValueError("claims must be a list")
    claims = []
    for item in raw_claims:
        if not isinstance(item, dict):
            raise ValueError("Each claim must be an object")
        text = item.get("text")
        supported = item.get("supported")
        if not isinstance(text, str) or not text.strip() or type(supported) is not bool:
            raise ValueError("Each claim needs string text and boolean supported")
        source_id = item.get("source_id")
        start_line = item.get("start_line")
        end_line = item.get("end_line")
        if source_id is not None and not isinstance(source_id, str):
            raise ValueError("source_id must be a string or null")
        for line in (start_line, end_line):
            if line is not None and (type(line) is not int or line < 1):
                raise ValueError("start_line/end_line must be positive integers or null")
        claims.append(
            {
                "text": text.strip(),
                "supported": supported,
                "source_id": source_id,
                "start_line": start_line,
                "end_line": end_line,
                "reason": str(item.get("reason") or ""),
            }
        )
    supported = sum(1 for claim in claims if claim["supported"])
    checked = len(claims)
    return {
        "claims": claims,
        "supported": supported,
        "checked": checked,
        "value": supported / checked if checked else None,
        "rubric_version": VERSION,
    }
