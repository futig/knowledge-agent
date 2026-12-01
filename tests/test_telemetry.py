import json
import uuid
from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from knowledge_agent.telemetry import Telemetry, mask_content

from .conftest import finish


class FakeClient:
    def __init__(self):
        self.calls = []
        self.span = Mock()

    @contextmanager
    def start_as_current_observation(self, **fields):
        self.calls.append(fields)
        yield self.span


def test_content_is_masked_by_default_and_explicit_capture_is_separate():
    client = FakeClient()
    with Telemetry(client).observe("test", input="private question") as span:
        span.update(output="private note")
    assert "private" not in json.dumps(client.calls)
    assert "sha256" in client.calls[0]["input"]
    assert "private" not in str(client.span.update.call_args)
    with Telemetry(client, capture_content=True).observe("test", input="allowed") as span:
        span.update(output="allowed")
    assert client.calls[-1]["input"] == "allowed"


@pytest.mark.parametrize("phase", ["enter", "update", "exit"])
def test_export_failures_do_not_repeat_or_block_business_operation(phase):
    class Broken(FakeClient):
        @contextmanager
        def start_as_current_observation(self, **fields):
            if phase == "enter":
                raise RuntimeError("export failed")
            if phase == "update":
                self.span.update.side_effect = RuntimeError("update failed")
            yield self.span
            if phase == "exit":
                raise RuntimeError("exit failed")

    ran = []
    with Telemetry(Broken()).observe("business") as span:
        ran.append("exactly once")
        span.update(output="done")
    assert ran == ["exactly once"]


def test_business_exception_propagates_without_exporting_its_text():
    client = FakeClient()
    with pytest.raises(ValueError, match="secret"), Telemetry(client).observe("business"):
        raise ValueError("secret-token")
    assert "secret" not in str(client.span.update.call_args)
    assert client.span.update.call_args.kwargs["status_message"] == "ValueError"


def test_domain_events_are_mirrored_to_langfuse():
    client = FakeClient()
    Telemetry(client).event("a" * 32, "confirmation", proposal_id="proposal", approve=True)
    assert client.calls[0]["name"] == "event.confirmation"
    assert client.calls[0]["metadata"] == {"proposal_id": "proposal", "approve": True}


def test_real_sdk_v5_exports_manual_spans_without_network(env):
    pytest.importorskip("langfuse")
    from langfuse import Langfuse
    from openai.types.chat import ChatCompletion
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from pydantic import SecretStr

    from knowledge_agent.llm import APIModel

    service, _, _ = env
    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key="pk-lf-test-" + uuid.uuid4().hex,
        secret_key="test-secret",
        base_url="http://localhost:1",
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
    )
    telemetry = Telemetry(client)
    service.telemetry = service.agent.telemetry = service.proposals.telemetry = telemetry
    config = service.settings.model_copy(update={"llm_api_key": SecretStr("test-key")})
    model = APIModel(config, telemetry)
    service.model = service.agent.model = model
    actions = [
        ("read_note", {"path": "RAG.md", "start_line": 1}),
        (
            "finish_answer",
            {
                "conclusion": "Ответ по базе.",
                "points": ["Пункт один.", "Пункт два."],
                "sources": [{"source_id": "note:RAG.md"}],
                "insufficient_evidence": False,
                "clarification": False,
            },
        ),
    ]
    responses = [
        ChatCompletion.model_validate(
            {
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "model": "test",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": f"call-{i}",
                                    "type": "function",
                                    "function": {"name": name, "arguments": json.dumps(args)},
                                }
                            ],
                        },
                    }
                ],
            }
        )
        for i, (name, args) in enumerate(actions)
    ]
    model.client.chat.completions.create = Mock(side_effect=responses)
    result = service.ask(42, "private question")
    client.flush()
    spans = exporter.get_finished_spans()
    assert {s.name for s in spans} >= {
        "agent.request",
        "agent.decision",
    }
    assert all(f"{s.context.trace_id:032x}" == result["request_id"] for s in spans)
    root = next(s for s in spans if s.name == "agent.request")
    assert all(s.parent.span_id == root.context.span_id for s in spans if s is not root)
    assert "private question" not in str([s.attributes for s in spans])
    assert result["metrics"]["token_usage"]["input_tokens"] == 20
    assert result["metrics"]["token_usage"]["output_tokens"] == 10


def test_langgraph_callbacks_export_node_spans_without_content(env):
    pytest.importorskip("langfuse")
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    service, model, _ = env
    exporter = InMemorySpanExporter()
    public_key = "pk-lf-test-" + uuid.uuid4().hex
    client = Langfuse(
        public_key=public_key,
        secret_key="test-secret",
        base_url="http://localhost:1",
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
        mask=mask_content,
    )
    telemetry = Telemetry(client, capture_content=False, public_key=public_key)
    service.telemetry = service.agent.telemetry = service.proposals.telemetry = telemetry
    model.actions = [
        ("read_note", {"path": "RAG.md", "start_line": 1}),
        finish("Ответ по базе."),
    ]
    result = service.ask(42, "private question")
    client.flush()
    spans = exporter.get_finished_spans()
    assert {s.name for s in spans} >= {
        "LangGraph",
        "prepare",
        "model",
        "tools",
        "read_note",
        "finish_answer",
    }
    assert sum(s.name == "read_note" for s in spans) == 1
    assert sum(s.name == "finish_answer" for s in spans) == 1
    assert all(f"{s.context.trace_id:032x}" == result["request_id"] for s in spans)
    request_span = next(s for s in spans if s.name == "agent.request")
    graph_span = next(s for s in spans if s.name == "LangGraph")
    assert graph_span.parent.span_id == request_span.context.span_id
    attributes = str([s.attributes for s in spans])
    assert "private question" not in attributes
    assert "Ответ по базе" not in attributes
    assert "sha256" in attributes
