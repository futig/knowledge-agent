"""Aggregate the two live metrics: Task Success Rate and Groundedness."""


def fraction(numerator: int, denominator: int):
    return numerator / denominator if denominator else None


def summarize_live(cases: list[dict], total_cases: int | None = None) -> dict:
    """Aggregate judged cases with explicit numerators and denominators."""
    total = len(cases) if total_cases is None else total_cases
    task_values = []
    error_count = 0
    supported_total = 0
    checked_total = 0
    grounded_cases = 0

    for case in cases:
        if case.get("error"):
            error_count += 1
        scores = case.get("scores") or {}
        task = scores.get("task_success") or {}
        if isinstance(task.get("value"), bool):
            task_values.append(task["value"])
        grounded = scores.get("groundedness") or {}
        supported = grounded.get("supported")
        checked = grounded.get("checked")
        if type(supported) is int and type(checked) is int:
            supported_total += supported
            checked_total += checked
            grounded_cases += 1

    successes = sum(task_values)
    labeled = len(task_values)
    status = "final" if total and labeled == total else "preliminary"
    return {
        "total_cases": total,
        "errors": error_count,
        "task_success_rate": {
            "value": fraction(successes, labeled),
            "numerator": successes,
            "denominator": labeled,
            "n": labeled,
        },
        "groundedness": {
            "value": fraction(supported_total, checked_total),
            "numerator": supported_total,
            "denominator": checked_total,
            "annotated_cases": grounded_cases,
        },
        "coverage": {
            "judged_cases": labeled,
            "total_cases": total,
            "status": status,
        },
    }
