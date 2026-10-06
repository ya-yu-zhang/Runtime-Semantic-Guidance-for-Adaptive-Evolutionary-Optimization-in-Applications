#!/usr/bin/env python3
"""
Test Runner for SLIM-SACCCA Framework

Run all unit tests in the tests directory.
"""

import unittest
import sys
import os
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def run_all_tests(verbosity=2):
    """
    Run all tests in the tests directory
    
    Args:
        verbosity: Test output verbosity (0=quiet, 1=normal, 2=verbose)
    
    Returns:
        TestResult object
    """
    print("="*70)
    print("  SLIM-SACCCA Unit Test Suite")
    print("="*70)
    print()
    
    # Discover and run all tests
    loader = unittest.TestLoader()
    start_dir = Path(__file__).parent
    suite = loader.discover(start_dir, pattern='test_*.py')
    
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    # Print summary
    print()
    print("="*70)
    print("  Test Summary")
    print("="*70)
    print(f"Tests run:     {result.testsRun}")
    print(f"Successes:     {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures:      {len(result.failures)}")
    print(f"Errors:        {len(result.errors)}")
    print(f"Skipped:       {len(result.skipped)}")
    print("="*70)
    
    return result


def run_specific_test(test_module, verbosity=2):
    """
    Run a specific test module
    
    Args:
        test_module: Module name (e.g., 'test_core.test_ccca_base')
        verbosity: Test output verbosity
    """
    print(f"Running tests from: {test_module}")
    print()
    
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromName(test_module)
    
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    return result


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run SLIM-SACCCA unit tests')
    parser.add_argument(
        'test_module',
        nargs='?',
        help='Specific test module to run (e.g., test_core.test_ccca_base)'
    )
    parser.add_argument(
        '-v', '--verbosity',
        type=int,
        choices=[0, 1, 2],
        default=2,
        help='Test output verbosity (0=quiet, 1=normal, 2=verbose)'
    )
    parser.add_argument(
        '-q', '--quiet',
        action='store_true',
        help='Quiet mode (equivalent to -v 0)'
    )
    
    args = parser.parse_args()
    
    verbosity = 0 if args.quiet else args.verbosity
    
    if args.test_module:
        result = run_specific_test(args.test_module, verbosity)
    else:
        result = run_all_tests(verbosity)
    
    # Exit with error code if tests failed
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
