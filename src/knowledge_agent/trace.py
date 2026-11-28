import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from .telemetry import Telemetry


class Trace:
    def __init__(
        self,
        path: Path,
        content: bool = False,
        telemetry: Telemetry | None = None,
        enabled: bool = True,
    ):
        self.path, self.content, self.enabled = path, content, enabled
        self.telemetry = telemetry or Telemetry()

    def event(self, request_id: str, event: str, **fields):
        if event in {"confirmation", "applied", "proposal_created", "recovered", "request_error"}:
            metadata = {
                k: v
                for k, v in fields.items()
                if k in {"proposal_id", "approve", "status", "error_type"}
            }
            with self.telemetry.observe("event." + event, trace_id=request_id, metadata=metadata):
                pass
        if not self.enabled:
            return
        if not self.content:
            for key in ("arguments", "result", "input", "output"):
                if key in fields:
                    raw = json.dumps(fields[key], ensure_ascii=False).encode()
                    fields[key] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        record = {
            "time": datetime.now(UTC).isoformat(),
            "request_id": request_id,
            "event": event,
            **fields,
        }
        data = (json.dumps(record, ensure_ascii=False) + "\n").encode()
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
