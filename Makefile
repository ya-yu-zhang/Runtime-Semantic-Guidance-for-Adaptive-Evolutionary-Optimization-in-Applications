.PHONY: help install test lint format docs clean docker-build

help:
	@echo "SLIM-SACCCA Development Commands"
	@echo "================================="
	@echo "make install      Install dependencies"
	@echo "make install-dev  Install with dev tools"
	@echo "make test         Run test suite"
	@echo "make test-cov     Run tests with coverage report"
	@echo "make lint         Run linters (flake8, black, isort)"
	@echo "make format       Auto-format code"
	@echo "make docs         Build HTML documentation"
	@echo "make clean        Remove build artifacts"
	@echo "make docker-build Build Docker image"

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install -e ".[dev]"

test:
	python -m pytest tests/ -v

test-cov:
	python -m pytest tests/ -v --cov=core --cov=models --cov=utils --cov-report=term-missing

lint:
	flake8 core/ models/ utils/ --max-line-length=100
	black --check core/ models/ utils/
	isort --check-only core/ models/ utils/

format:
	black core/ models/ utils/
	isort core/ models/ utils/

docs:
	cd docs && sphinx-build -b html . _build/html

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .coverage htmlcov/ docs/_build/ dist/ build/ *.egg-info/

docker-build:
	docker build -t slim-saccca:latest .
