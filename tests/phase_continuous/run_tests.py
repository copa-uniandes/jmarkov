"""
run_tests.py

Runs the continuous phase-type test suite.

Usage, from the repository root or from this folder:
    python3 tests/phase_cont/run_tests.py        # verbose
    python3 tests/phase_cont/run_tests.py -q     # one dot per test

It uses pytest when it is installed (equivalent to
``python3 -m pytest tests/phase_cont``); these tests are written as pytest
functions, so pytest is required to run them.

Correspondence with jMarkov's jphase tests
------------------------------------------
    Java                                       Python
    ----------------------------------------   ------------------------
    DenseContProbTest, SparseContProbTest      test_cont_prob.py
    DenseContMomentTest, SparseContMomentTest  test_cont_moment.py
    DenseContClosureTest, SparseContClosureTest test_cont_closure.py
    DenseContMomentTest (dense only)           test_cont_phase_var.py

The Java reference values of the probability tests are in
java_reference_values.py.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import os
import sys
import unittest

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    sys.path[:0] = [here, root]
    quiet = "-q" in sys.argv

    try:
        import pytest
    except ImportError:
        pytest = None

    if pytest is not None:
        # pytest also collects the plain test functions (not only TestCase classes).
        sys.exit(pytest.main([here, "-q" if quiet else "-v", "-p", "no:cacheprovider"]))

    print("pytest is not installed: running only the unittest.TestCase tests.")
    suite = unittest.defaultTestLoader.discover(here, pattern="test_*.py",
                                                top_level_dir=here)
    result = unittest.TextTestRunner(verbosity=1 if quiet else 2).run(suite)
    print()
    print("=" * 70)
    print(f"Tests run: {result.testsRun}   "
          f"failures: {len(result.failures)}   errors: {len(result.errors)}")
    print("RESULT:", "ALL TESTS PASSED" if result.wasSuccessful() else "FAILED")
    print("=" * 70)
    sys.exit(0 if result.wasSuccessful() else 1)
