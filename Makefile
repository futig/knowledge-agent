.PHONY: install check test rubric run
install:
	python -m pip install --require-hashes -r requirements-dev.lock
	python -m pip install --no-deps --no-build-isolation -e .
check:
	ruff check src tests evals
	ruff format --check src tests evals
test:
	pytest --cov=knowledge_agent --cov-report=term-missing
rubric:
	python -m evals.run
run:
	knowledge-agent run
