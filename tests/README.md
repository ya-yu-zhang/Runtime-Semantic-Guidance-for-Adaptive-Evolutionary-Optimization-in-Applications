# SLIM-SACCCA Test Suite

This directory contains unit tests for the SLIM-SACCCA framework.

## Directory Structure

```
tests/
├── README.md                  # This file
├── run_tests.py              # Test runner script
└── test_core/                # Core module tests
    ├── __init__.py
    ├── test_ccca_base.py     # CCCA base algorithm tests
    ├── test_config_validator.py  # Configuration validation tests
    └── test_exceptions.py    # Exception handling tests
```

## Running Tests

### Run All Tests

```bash
# Verbose output (default)
python tests/run_tests.py

# Normal output
python tests/run_tests.py -v 1

# Quiet output
python tests/run_tests.py -q
```

### Run Specific Test Module

```bash
# Run CCCA base tests
python tests/run_tests.py test_core.test_ccca_base

# Run configuration validator tests
python tests/run_tests.py test_core.test_config_validator

# Run exception tests
python tests/run_tests.py test_core.test_exceptions
```

### Using unittest Directly

```bash
# Run all tests
python -m unittest discover tests

# Run specific test file
python -m unittest tests.test_core.test_ccca_base

# Run specific test class
python -m unittest tests.test_core.test_ccca_base.TestCCCABase

# Run specific test method
python -m unittest tests.test_core.test_ccca_base.TestCCCABase.test_initialization
```

## Test Coverage

### Core Module (test_core/)

#### test_ccca_base.py ✅
- Initialization
- Population initialization
- Fitness evaluation
- Fitness caching
- Optimization execution
- Reproducibility

#### test_config_validator.py ✅
- Default configuration structure
- **Core innovations enabled by default** (CRITICAL TEST!)
- CCCA configuration validation
- Invalid parameter detection
- Missing parameter handling
- Parameter range validation

#### test_exceptions.py ✅
- Base exception
- Configuration errors
- Optimization errors
- LLM errors
- RL errors
- Constraint violations
- Exception hierarchy

## Critical Tests

### 🔴 Core Innovation Tests

The following tests are **CRITICAL** and must ALWAYS pass:

```python
def test_core_innovations_enabled_by_default(self):
    """Test that core innovations are enabled by default"""
    config = get_default_config()
    
    # CRITICAL: Core innovations must be enabled!
    assert config['enable_knowledge_graph'] == True
    assert config['enable_distillation'] == True
```

**Why this matters:** These tests ensure that the core innovations (knowledge graph and contrastive distillation) are enabled by default. If these tests fail, the framework will perform like a basic CCCA without the key innovations that distinguish this work.

## Writing New Tests

### Test Template

```python
"""
Unit Tests for [Module Name]
"""

import unittest
from core.[module] import [ClassName]


class Test[ClassName](unittest.TestCase):
    """Test cases for [ClassName]"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Initialize test data here
        pass
    
    def tearDown(self):
        """Clean up after tests"""
        # Clean up resources here
        pass
    
    def test_[feature_name](self):
        """Test [feature description]"""
        # Arrange
        # Act
        # Assert
        pass


if __name__ == '__main__':
    unittest.main()
```

### Best Practices

1. **Test Naming**: Use descriptive names starting with `test_`
2. **Test Independence**: Each test should be independent
3. **Setup/Teardown**: Use `setUp()` and `tearDown()` for common setup
4. **Assertions**: Use specific assertion methods (e.g., `assertEqual`, `assertTrue`)
5. **Documentation**: Add docstrings explaining what each test checks
6. **Coverage**: Aim for high test coverage (>80%)

### Example Test

```python
def test_population_size_adaptive(self):
    """Test that population size adapts to problem dimension"""
    from core.adaptive_params import AdaptiveParameterCalculator
    
    calc = AdaptiveParameterCalculator()
    
    # Test different dimensions
    self.assertEqual(calc.calculate_population_size(10), 30)   # Min bound
    self.assertEqual(calc.calculate_population_size(30), 60)   # 2*dim
    self.assertEqual(calc.calculate_population_size(100), 100) # Max bound
```

## Continuous Integration

Tests should be run automatically:
- Before committing code
- Before merging pull requests
- In CI/CD pipeline

### Pre-commit Hook

Create `.git/hooks/pre-commit`:

```bash
#!/bin/sh
echo "Running tests..."
python tests/run_tests.py -q
if [ $? -ne 0 ]; then
    echo "Tests failed! Commit aborted."
    exit 1
fi
```

## Test Results

### Expected Output

```
======================================================================
  SLIM-SACCCA Unit Test Suite
======================================================================

test_ccca_base.py ............ OK
test_config_validator.py ..... OK
test_exceptions.py ........... OK

======================================================================
  Test Summary
======================================================================
Tests run:     25
Successes:     25
Failures:      0
Errors:        0
Skipped:       0
======================================================================
```

## Troubleshooting

### Common Issues

1. **Import Errors**
   ```
   ModuleNotFoundError: No module named 'core'
   ```
   Solution: Run tests from project root or use `run_tests.py`

2. **Test Failures After Config Changes**
   - Check if default values in `config_validator.py` match `config.yaml`
   - Ensure core innovations are enabled by default

3. **Random Test Failures**
   - Use fixed random seeds for reproducibility
   - Check for test independence

## Future Tests

### TODO: Add Tests For

- [ ] LLM Orchestrator
- [ ] Knowledge Graph Memory
- [ ] Contrastive Distillation
- [ ] Advanced Features
- [ ] Integration Module
- [ ] Runner Module

## Contributing

When adding new features:
1. Write tests first (TDD approach)
2. Ensure tests pass before committing
3. Maintain >80% code coverage
4. Document test purpose and expected behavior

## Contact

For test-related questions or issues, please refer to the main project README or open an issue.

---

**Last Updated:** 2025-11-29  
**Test Framework Version:** 1.0.0  
**Status:** ✅ Active
