"""Deterministic rubric registry for the public evaluation suite."""

from ..harness import fixture_digest
from . import approval_gate, citation_integrity, retrieval_quality

RUBRICS = (approval_gate, retrieval_quality, citation_integrity)


def run_all() -> dict:
    rubrics = [module.run() for module in RUBRICS]
    passed = sum(1 for item in rubrics if item["status"] == "pass")
    return {
        "schema": "knowledge-agent-rubrics/v1",
        "fixture_corpus_sha256": fixture_digest(),
        "rubrics": rubrics,
        "overall": {
            "status": "pass" if passed == len(rubrics) else "fail",
            "passed": passed,
            "total": len(rubrics),
        },
    }


__all__ = ["RUBRICS", "fixture_digest", "run_all"]
