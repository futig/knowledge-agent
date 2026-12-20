import contextvars
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager, suppress
from typing import Any


class TaskAborted(BaseException):
    """Raised when a task must stop before its next expensive step."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


class TaskControl:
    def __init__(
        self,
        *,
        timeout_seconds: float | None = None,
        max_tokens: int | None = None,
        on_progress: Callable[[dict], None] | None = None,
    ):
        self.deadline = (
            time.monotonic() + timeout_seconds if timeout_seconds and timeout_seconds > 0 else None
        )
        self.max_tokens = max_tokens
        self.on_progress = on_progress
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._reason = "cancelled"

    @property
    def cancel_requested(self) -> bool:
        return self._cancel.is_set()

    def remaining_seconds(self) -> float | None:
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - time.monotonic())

    def cancel(self, reason: str = "cancelled") -> None:
        with self._lock:
            self._reason = reason
        self._cancel.set()

    def check(self) -> None:
        if self._cancel.is_set():
            with self._lock:
                reason = self._reason
            raise TaskAborted(reason)
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TaskAborted("timeout")

    def check_usage(self, usage: dict | None) -> None:
        if not usage or not self.max_tokens:
            return
        total = int(usage.get("input_tokens", 0) or 0) + int(usage.get("output_tokens", 0) or 0)
        if total > self.max_tokens:
            raise TaskAborted("token_budget")

    def progress(self, message: str, **fields: Any) -> None:
        if self.on_progress is None:
            return
        # UI progress must never break the agent task.
        with suppress(Exception):
            self.on_progress({"message": message, **fields})


_CURRENT: contextvars.ContextVar[TaskControl | None] = contextvars.ContextVar(
    "knowledge_agent_task_control", default=None
)


@contextmanager
def use_control(control: TaskControl):
    token = _CURRENT.set(control)
    try:
        yield control
    finally:
        _CURRENT.reset(token)


def current_control() -> TaskControl | None:
    return _CURRENT.get()


def check_control() -> None:
    control = _CURRENT.get()
    if control is not None:
        control.check()


def check_usage(usage: dict | None) -> None:
    control = _CURRENT.get()
    if control is not None:
        control.check_usage(usage)


def report_progress(message: str, **fields: Any) -> None:
    control = _CURRENT.get()
    if control is not None:
        control.progress(message, **fields)
