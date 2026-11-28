.PHONY: install check test demo run
install:
	python -m pip install --require-hashes -r requirements-dev.lock
	python -m pip install --no-deps --no-build-isolation -e .
check:
	ruff check src tests scripts
	ruff format --check src tests scripts
test:
	pytest --cov=knowledge_agent --cov-report=term-missing
demo:
	knowledge-agent demo
run:
	knowledge-agent run
