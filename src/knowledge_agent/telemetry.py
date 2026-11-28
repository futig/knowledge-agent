"""Opt-in Langfuse v5 tracing. Export errors never replay business operations."""

import hashlib
import json
import logging
from contextlib import contextmanager

from .models import AgentError

LOG = logging.getLogger(__name__)


def fingerprint(value):
    raw = json.dumps(value, ensure_ascii=False, default=str).encode()
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


class SafeObservation:
    def __init__(self, raw, capture: bool):
        self.raw, self.capture = raw, capture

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
    def __init__(self, client=None, *, capture_content: bool = False):
        self.client, self.capture = client, capture_content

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
        client = Langfuse(
            public_key=settings.langfuse_public_key.get_secret_value(),
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            base_url=settings.langfuse_base_url,
            timeout=5,
            environment="local-study",
            release="0.2.0",
        )
        return cls(client, capture_content=settings.langfuse_capture_content)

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
