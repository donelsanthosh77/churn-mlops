"""Tests for the paired bootstrap used by the promotion rule."""

from __future__ import annotations

import numpy as np

from churn.stats import paired_bootstrap


def test_identical_models_show_no_difference():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    proba = rng.random(500)
    result = paired_bootstrap(y, proba, proba, n_resamples=200)
    assert result["diff"] == 0.0
    assert result["low"] == result["high"] == 0.0


def test_clearly_better_model_wins_with_confidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    noise = rng.random(500)
    weak = 0.2 * y + noise  # barely informative
    strong = 0.8 * y + noise  # much more informative
    result = paired_bootstrap(y, weak, strong, n_resamples=200)
    assert result["low"] > 0  # the whole 95 % interval is above zero
    assert result["p_better"] > 0.95
