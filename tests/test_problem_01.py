"""Checks for the LIME explanation problem."""

import numpy as np

from assignment.problem_01 import problem_01


def test_problem_01_returns_expected_feature_key():
    # Dataset generation and LIME both draw from NumPy's global random state.
    state = np.random.get_state()
    try:
        np.random.seed(42)
        assert problem_01() == 1
    finally:
        np.random.set_state(state)
