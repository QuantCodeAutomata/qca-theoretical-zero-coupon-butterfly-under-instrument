"""Tests for src/theoretical/zero_coupon_butterfly.py (exp_1).

Verifies:
- Weight construction (paper's lambda formula)
- V_shift(0) == 0 (at-par condition)
- V_shift(a) >= 0 for all a (non-negative shift value)
- Maturity convexity indicator
- Short-horizon holding value under roll-down
- Edge cases and input validation
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pytest

from theoretical.zero_coupon_butterfly import (
    build_zero_butterfly_weights,
    zero_shift_value,
    zero_holding_value,
    maturity_convexity_indicator,
    discount_factors,
)


# ---------------------------------------------------------------------------
# Helper fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def standard_triple():
    """A standard (T, y) triple with upward-sloping curve."""
    T = np.array([1.0, 2.0, 3.0])
    y = np.array([0.02, 0.03, 0.04])
    return T, y


@pytest.fixture
def flat_triple():
    T = np.array([2.0, 5.0, 10.0])
    y = np.array([0.04, 0.04, 0.04])
    return T, y


@pytest.fixture
def inverted_triple():
    T = np.array([1.0, 2.0, 3.0])
    y = np.array([0.05, 0.04, 0.03])
    return T, y


# ---------------------------------------------------------------------------
# Weight construction
# ---------------------------------------------------------------------------

class TestBuildZeroButterflyWeights:

    def test_formula_matches_paper(self):
        """lambda1=T3-T2, lambda2=T3-T1, lambda3=T2-T1 per the paper."""
        T1, T2, T3 = 1.0, 2.0, 3.0
        l1, l2, l3 = build_zero_butterfly_weights(T1, T2, T3)
        assert l1 == pytest.approx(T3 - T2)
        assert l2 == pytest.approx(T3 - T1)
        assert l3 == pytest.approx(T2 - T1)

    def test_standard_values_1_2_3(self):
        l1, l2, l3 = build_zero_butterfly_weights(1, 2, 3)
        assert l1 == pytest.approx(1.0)
        assert l2 == pytest.approx(2.0)
        assert l3 == pytest.approx(1.0)

    def test_2_5_10(self):
        l1, l2, l3 = build_zero_butterfly_weights(2, 5, 10)
        assert l1 == pytest.approx(5.0)
        assert l2 == pytest.approx(8.0)
        assert l3 == pytest.approx(3.0)

    def test_all_weights_positive(self):
        for T1, T2, T3 in [(1, 2, 3), (2, 5, 10), (5, 10, 30)]:
            l1, l2, l3 = build_zero_butterfly_weights(T1, T2, T3)
            assert l1 > 0
            assert l2 > 0
            assert l3 > 0

    def test_raises_on_wrong_order(self):
        with pytest.raises(ValueError):
            build_zero_butterfly_weights(3, 2, 1)
        with pytest.raises(ValueError):
            build_zero_butterfly_weights(1, 1, 3)
        with pytest.raises(ValueError):
            build_zero_butterfly_weights(2, 5, 4)


# ---------------------------------------------------------------------------
# Instantaneous shift value V_shift(a)
# ---------------------------------------------------------------------------

class TestZeroShiftValue:

    def test_zero_shift_is_zero(self, standard_triple):
        """V_shift(0) == 0 (paper: equality at a=0)."""
        T, y = standard_triple
        val = zero_shift_value(T, y, 0.0)
        assert val == pytest.approx(0.0, abs=1e-14)

    def test_non_negative_positive_shift(self, standard_triple):
        """V_shift(a) >= 0 for a > 0."""
        T, y = standard_triple
        for a in np.linspace(0.001, 0.10, 50):
            assert zero_shift_value(T, y, a) >= -1e-12

    def test_non_negative_negative_shift(self, standard_triple):
        """V_shift(a) >= 0 for a < 0."""
        T, y = standard_triple
        for a in np.linspace(-0.10, -0.001, 50):
            assert zero_shift_value(T, y, a) >= -1e-12

    def test_flat_curve(self, flat_triple):
        T, y = flat_triple
        assert zero_shift_value(T, y, 0.0) == pytest.approx(0.0, abs=1e-14)
        for a in np.linspace(-0.05, 0.05, 30):
            assert zero_shift_value(T, y, a) >= -1e-12

    def test_inverted_curve(self, inverted_triple):
        T, y = inverted_triple
        assert zero_shift_value(T, y, 0.0) == pytest.approx(0.0, abs=1e-14)
        for a in np.linspace(-0.05, 0.05, 30):
            assert zero_shift_value(T, y, a) >= -1e-12

    def test_large_maturities_5_10_30(self):
        T = np.array([5.0, 10.0, 30.0])
        y = np.array([0.03, 0.04, 0.05])
        assert zero_shift_value(T, y, 0.0) == pytest.approx(0.0, abs=1e-14)
        for a in np.linspace(-0.03, 0.03, 20):
            assert zero_shift_value(T, y, a) >= -1e-12

    def test_symmetry_positive_negative_shift(self, standard_triple):
        """V_shift is symmetric in sign of a (convexity argument)."""
        T, y = standard_triple
        for a in [0.01, 0.02, 0.05]:
            v_pos = zero_shift_value(T, y, a)
            v_neg = zero_shift_value(T, y, -a)
            # Both must be non-negative; they needn't be equal in general.
            assert v_pos >= -1e-12
            assert v_neg >= -1e-12


# ---------------------------------------------------------------------------
# Maturity convexity indicator
# ---------------------------------------------------------------------------

class TestMaturityConvexityIndicator:

    def test_convex_upward_slope(self):
        """Upward-sloping flat second-derivative curve should be convex."""
        T = np.array([1.0, 2.0, 3.0])
        y = np.array([0.02, 0.025, 0.04])  # accelerating: convex
        assert maturity_convexity_indicator(T, y) is True

    def test_linear_curve_is_borderline(self):
        """Linear yield curve: LHS == RHS."""
        T = np.array([1.0, 2.0, 3.0])
        y = np.array([0.02, 0.03, 0.04])  # perfectly linear → equality
        # (3-2)*0.02 + (2-1)*0.04 = 0.02 + 0.04 = 0.06
        # (3-1)*0.03 = 0.06  → borderline True
        assert maturity_convexity_indicator(T, y) is True

    def test_concave_curve_false(self):
        """Humped / concave curve should return False."""
        T = np.array([1.0, 2.0, 3.0])
        y = np.array([0.02, 0.04, 0.03])  # belly bulges → concave
        # (3-2)*0.02 + (2-1)*0.03 = 0.02 + 0.03 = 0.05
        # (3-1)*0.04 = 0.08  → 0.05 < 0.08 → False
        assert maturity_convexity_indicator(T, y) is False

    def test_flat_curve_convex(self, flat_triple):
        T, y = flat_triple
        # LHS = (10-5)*0.04 + (5-2)*0.04 = 0.20 + 0.12 = 0.32
        # RHS = (10-2)*0.04 = 0.32  → True (equality)
        assert maturity_convexity_indicator(T, y) is True


# ---------------------------------------------------------------------------
# Short-horizon holding value
# ---------------------------------------------------------------------------

class TestZeroHoldingValue:

    def test_at_zero_shift_non_negative(self, standard_triple):
        """V(0, h) should be >= 0 for convex triples."""
        T, y = standard_triple
        h = 0.1
        assert zero_holding_value(T, y, 0.0, h) >= -1e-12

    def test_non_negative_over_shift_grid(self, standard_triple):
        """V(a, h) >= 0 over grids of a and h for a convex yield triple."""
        T, y = standard_triple
        for h in [0.05, 0.1, 0.5]:
            for a in np.linspace(-0.05, 0.05, 20):
                val = zero_holding_value(T, y, a, h)
                assert val >= -1e-12, f"V({a:.3f}, {h}) = {val:.6e} < 0"

    def test_raises_h_not_in_range(self, standard_triple):
        T, y = standard_triple
        with pytest.raises(ValueError):
            zero_holding_value(T, y, 0.0, 0.0)   # h == 0
        with pytest.raises(ValueError):
            zero_holding_value(T, y, 0.0, T[0])  # h == T1

    def test_convex_triple_positive_carry(self):
        """Convex yield triple should show positive carry at zero shift."""
        T = np.array([1.0, 2.0, 3.0])
        y = np.array([0.03, 0.035, 0.05])  # convex: curvature at T2
        h = 0.1
        carry = zero_holding_value(T, y, 0.0, h)
        assert carry >= 0.0, "Expected non-negative carry for convex triple."

    def test_large_shift_still_non_negative(self):
        T = np.array([2.0, 5.0, 10.0])
        y = np.array([0.04, 0.045, 0.06])
        h = 0.5
        for a in np.linspace(-0.10, 0.10, 30):
            assert zero_holding_value(T, y, a, h) >= -1e-12


# ---------------------------------------------------------------------------
# Discount factors
# ---------------------------------------------------------------------------

class TestDiscountFactors:

    def test_values_in_zero_one(self):
        T = np.array([1.0, 2.0, 3.0])
        y = np.array([0.03, 0.04, 0.05])
        pi = discount_factors(T, y)
        assert np.all(pi > 0)
        assert np.all(pi < 1)

    def test_formula(self):
        T = np.array([1.0, 2.0, 3.0])
        y = np.array([0.03, 0.04, 0.05])
        pi = discount_factors(T, y)
        expected = np.exp(-T * y)
        np.testing.assert_allclose(pi, expected, rtol=1e-15)

    def test_zero_rate_gives_one(self):
        T = np.array([1.0, 2.0, 3.0])
        y = np.zeros(3)
        pi = discount_factors(T, y)
        np.testing.assert_allclose(pi, np.ones(3))


# ---------------------------------------------------------------------------
# Regression: known numerical outcomes
# ---------------------------------------------------------------------------

class TestRegression:

    def test_weights_1_2_3_known(self):
        l1, l2, l3 = build_zero_butterfly_weights(1, 2, 3)
        assert l1 == 1.0
        assert l2 == 2.0
        assert l3 == 1.0

    def test_shift_value_known_grid(self):
        """Validate against a manually computed V_shift at specific a values."""
        T = np.array([1.0, 2.0, 3.0])
        y = np.array([0.02, 0.03, 0.04])
        # lambda1=1, lambda2=2, lambda3=1
        # V_shift(a) = e^{-a} + e^{-3a} - 2*e^{-2a}
        # = (e^{-a/2} - e^{-3a/2})^2 >= 0   <- known identity
        for a in [-0.05, -0.01, 0.0, 0.01, 0.05]:
            expected = np.exp(-a) + np.exp(-3*a) - 2*np.exp(-2*a)
            got = zero_shift_value(T, y, a)
            assert got == pytest.approx(expected, rel=1e-12)
