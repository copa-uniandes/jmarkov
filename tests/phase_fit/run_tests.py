"""
run_tests.py

Runs the test suite of the fitting algorithms (jPhaseFit).

Usage, from the repository root or from this folder:
    python3 tests/phase_fit/run_tests.py        # verbose
    python3 tests/phase_fit/run_tests.py -q     # one dot per test

It uses pytest when it is installed (equivalent to
python3 -m pytest tests/phase_fit); otherwise it falls back to unittest,
which only finds the unittest.TestCase classes.

Files
-----
    test_fit_utils.py           fitter_utils.py: sample moments, order-two solution
    test_em_hyper_expo_fit.py   fitter_utils.py (EM), AbstractContPhaseFitter,
                                EMHyperExpoFit
    test_em_cont_fits.py        EMHyperErlangFit, EMPhaseFit (pytest)
    test_moments_cont_fits.py   MomentsACPH2Fit, MomentsACPHFit, MomentsECCompleteFit,
                                MomentsECPositiveFit
    test_moments_adph2_fit.py   AbstractDiscPhaseFitter, MomentsADPH2Fit
    test_basic_cases.py         one simple case per class with a known answer
                                (exponential, Erlang, geometric, small samples)

Java has no tests for jPhaseFit; the references are round trips (the moments
of known distributions must be matched), simulated samples, transcriptions
of the Java code where it is valid, and closed forms.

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
