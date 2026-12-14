"""
run_tests.py

Runs the discrete phase-type test suite (pytest if installed, otherwise unittest).

Usage, from the repository root or from this folder:
    python3 tests/phase_discrete/run_tests.py        # verbose
    python3 tests/phase_discrete/run_tests.py -q     # one dot per test

With pytest installed it is equivalent to ``python3 -m pytest tests/phase_discrete``;
all these tests are unittest.TestCase classes, so they also run without it.

Correspondence with jMarkov's jphase tests
------------------------------------------
    Java (continuous only)          Python (discrete)
    -----------------------------   --------------------------------
    DenseContProbTest.java          test_dense_disc_prob.py
    DenseContMomentTest.java        test_dense_disc_moment.py
    DenseContClosureTest.java       test_dense_disc_closure.py
    SparseContProbTest.java         test_sparse_disc_prob.py
    SparseContMomentTest.java       test_sparse_disc_moment.py
    SparseContClosureTest.java      test_sparse_disc_closure.py
    (none)                          test_abstract_disc_phase_var.py
    (none)                          test_dense_disc_phase_var.py
    (none)                          test_sparse_disc_phase_var.py
    (none)                          test_matrix_utils.py

The fixtures are in discrete_fixtures.py and the expected values in
reference_values.py, which generate_reference_values.py regenerates in exact
rational arithmetic.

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
