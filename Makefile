.PHONY: install check test rubric rubrics live-dry-run live-eval live-report run

LIVE_RUN ?= live-01

install:
	python -m pip install --require-hashes -r requirements-dev.lock
	python -m pip install --no-deps --no-build-isolation -e .
check:
	ruff check src tests evals
	ruff format --check src tests evals
test:
	pytest --cov=knowledge_agent --cov-report=term-missing
rubric:
	python -m evals.deterministic.run
rubrics: rubric
live-dry-run:
	python -m evals.live.run collect --run $(LIVE_RUN) --dry-run
live-eval:
	python -m evals.live.run evaluate --run $(LIVE_RUN) --allow-paid
live-report:
	python -m evals.live.run report --run $(LIVE_RUN)
run:
	knowledge-agent run
