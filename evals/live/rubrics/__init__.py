"""Live judge rubrics: Task Success and Groundedness."""

from . import groundedness, task_success

RUBRICS = {
    task_success.RUBRIC_ID: task_success,
    groundedness.RUBRIC_ID: groundedness,
}

__all__ = ["RUBRICS", "groundedness", "task_success"]
