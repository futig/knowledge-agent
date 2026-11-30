.PHONY: install check test run
install:
	python -m pip install --require-hashes -r requirements-dev.lock
	python -m pip install --no-deps --no-build-isolation -e .
check:
	ruff check src tests
	ruff format --check src tests
test:
	pytest --cov=knowledge_agent --cov-report=term-missing
run:
	knowledge-agent run
