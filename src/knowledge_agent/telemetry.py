import hashlib
import json
import logging
from contextlib import contextmanager

from .models import AgentError

LOG = logging.getLogger(__name__)


def fingerprint(value):
    raw = json.dumps(value, ensure_ascii=False, default=str).encode()
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _is_fingerprint(value) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"bytes", "sha256"}
        and isinstance(value["bytes"], int)
        and isinstance(value["sha256"], str)
    )


_STRUCTURAL_KEYS = {
    "approve",
    "color",
    "error_type",
    "event",
    "finish_reason",
    "id",
    "is_langchain_root",
    "langgraph_checkpoint_ns",
    "langgraph_node",
    "langgraph_path",
    "langgraph_step",
    "langgraph_triggers",
    "ls_integration",
    "model",
    "name",
    "proposal_id",
    "request_id",
    "role",
    "status",
    "tags",
    "thread_id",
    "tool",
    "tool_call_id",
    "type",
    "waiting",
}


def _mask_value(value):
    if _is_fingerprint(value):
        return value
    if isinstance(value, dict):
        return {
            key: item if key in _STRUCTURAL_KEYS else _mask_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_mask_value(item) for item in value]
    if isinstance(value, (str, bytes)) or not isinstance(value, (int, float, bool, type(None))):
        return fingerprint(value)
    return value


def mask_content(*, data):
    """Recursively replace content with a fingerprint while preserving JSON shape."""
    return _mask_value(data)


class SafeObservation:
    def __init__(self, raw, capture: bool):
        self.raw, self.capture = raw, capture

    @property
    def span_id(self) -> str | None:
        otel_span = getattr(self.raw, "_otel_span", None)
        get_context = getattr(otel_span, "get_span_context", None)
        if get_context is None:
            return None
        span_id = getattr(get_context(), "span_id", 0)
        return format(span_id, "016x") if isinstance(span_id, int) and span_id else None

    def update(self, **fields):
        if self.raw is None:
            return
        if not self.capture:
            for name in ("input", "output"):
                if name in fields:
                    fields[name] = fingerprint(fields[name])
        try:
            self.raw.update(**fields)
        except Exception as exc:
            LOG.warning("Langfuse update unavailable: %s", type(exc).__name__)


class Telemetry:
    def __init__(
        self, client=None, *, capture_content: bool = False, public_key: str | None = None
    ):
        self.client, self.capture, self.public_key = client, capture_content, public_key

    @classmethod
    def from_settings(cls, settings):
        if not settings.langfuse_enabled:
            return cls()
        try:
            from langfuse import Langfuse
        except ImportError as exc:
            raise AgentError(
                "Установите requirements-langfuse.lock для включения Langfuse."
            ) from exc
        public_key = settings.langfuse_public_key.get_secret_value()
        client = Langfuse(
            public_key=public_key,
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            base_url=settings.langfuse_base_url,
            timeout=5,
            environment="local-study",
            release="0.3.0",
            mask=None if settings.langfuse_capture_content else mask_content,
        )
        return cls(
            client,
            capture_content=settings.langfuse_capture_content,
            public_key=public_key,
        )

    def callbacks(self, trace_id: str | None = None, parent_span_id: str | None = None) -> list:
        """LangChain callbacks that export LangGraph nodes/tools to the same Langfuse trace."""
        if self.client is None or not self.public_key:
            return []
        # A custom client without a mask must not receive callback content when
        # content capture is disabled.
        if not self.capture and getattr(self.client, "_mask", None) is None:
            LOG.warning("LangGraph callbacks disabled: Langfuse client has no mask")
            return []
        try:
            from langfuse.langchain import CallbackHandler

            context = None
            if trace_id:
                context = {"trace_id": trace_id}
                if parent_span_id:
                    context["parent_span_id"] = parent_span_id
            return [CallbackHandler(public_key=self.public_key, trace_context=context)]
        except Exception as exc:
            LOG.warning("LangGraph callbacks unavailable: %s", type(exc).__name__)
            return []

    def event(self, request_id: str, event: str, **fields):
        """Export selected domain events to Langfuse; no local trace file is written."""
        if event not in {
            "confirmation",
            "applied",
            "proposal_created",
            "proposal_revised",
            "recovered",
            "request_aborted",
            "request_error",
            "summary_error",
        }:
            return
        metadata = {
            key: value
            for key, value in fields.items()
            if key in {"proposal_id", "approve", "status", "error_type"}
        }
        with self.observe("event." + event, trace_id=request_id, metadata=metadata):
            pass

    @contextmanager
    def observe(self, name, *, kind="span", trace_id=None, input=None, **fields):
        manager, raw = None, None
        if self.client is not None:
            if input is not None:
                fields["input"] = input if self.capture else fingerprint(input)
            if trace_id:
                fields["trace_context"] = {"trace_id": trace_id}
            try:
                manager = self.client.start_as_current_observation(
                    name=name, as_type=kind, **fields
                )
                raw = manager.__enter__()
            except Exception as exc:
                manager = None
                LOG.warning("Langfuse observation unavailable: %s", type(exc).__name__)
        safe = SafeObservation(raw, self.capture)
        try:
            yield safe
        except BaseException as exc:
            safe.update(level="ERROR", status_message=type(exc).__name__)
            raise
        finally:
            if manager is not None:
                try:
                    # Do not forward exception strings or secrets to an SDK exporter.
                    manager.__exit__(None, None, None)
                except Exception as exc:
                    LOG.warning("Langfuse export unavailable: %s", type(exc).__name__)

    def score(self, trace_id: str, name: str, value: float):
        if self.client is None:
            return
        try:
            self.client.create_score(
                trace_id=trace_id, name=name, value=float(value), data_type="NUMERIC"
            )
        except Exception as exc:
            LOG.warning("Langfuse score unavailable: %s", type(exc).__name__)

    def close(self):
        if self.client is not None:
            try:
                self.client.shutdown()
            except Exception as exc:
                LOG.warning("Langfuse shutdown unavailable: %s", type(exc).__name__)
