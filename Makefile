.PHONY: install test lint

install:
	pip install -e ".[dev]"
	pre-commit install

test:
	pytest -v

lint:
	ruff check src tests
	ruff format --check src tests
