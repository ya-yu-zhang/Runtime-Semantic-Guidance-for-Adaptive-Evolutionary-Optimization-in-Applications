# Contributing to SLIM-SACCCA

Thank you for your interest in contributing! This document outlines the process for contributing to the project.

## Getting Started

1. Fork the repository and clone it locally
2. Create a virtual environment: `python -m venv venv && source venv/bin/activate` (Linux/macOS) or `python -m venv venv && venv\Scripts\activate` (Windows)
3. Install dependencies: `pip install -r requirements.txt`
4. Install dev tools: `pip install -e ".[dev]"`

## Development Workflow

### Branch Naming

- `feature/<description>` — New features
- `fix/<description>` — Bug fixes
- `docs/<description>` — Documentation changes
- `refactor/<description>` — Code refactoring

### Code Style

This project uses:
- **black** for code formatting (line length: 100)
- **isort** for import sorting
- **flake8** for linting
- **mypy** for type checking

Run before committing:
```bash
black core/ models/ utils/
isort core/ models/ utils/
flake8 core/ models/ utils/
```

### Testing

- Write tests for new features and bug fixes
- Place tests in the `tests/` directory
- Run the full suite: `python -m pytest tests/ -v`
- Target: all tests must pass before submitting a PR

### Commit Messages

Follow conventional commits format:
```
type(scope): short description

Longer description if needed.
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

## Pull Request Process

1. Ensure all tests pass locally
2. Update documentation if your changes affect the public API
3. Add a CHANGELOG entry under the `[Unreleased]` section
4. Open a PR against the `main` branch
5. Describe what your PR does and why
6. Link any related issues

## Reporting Bugs

Use the GitHub Issues tab. Include:
- SLIM-SACCCA version
- Python version and OS
- Minimal reproducible example
- Expected vs actual behavior
- Error traceback (if applicable)

## Feature Requests

Open an issue with the `enhancement` label. Describe:
- The problem you're trying to solve
- Your proposed solution
- Any alternatives you've considered

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
