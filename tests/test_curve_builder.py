"""Tests for src/empirical/curve_builder.py (used by exp_3, exp_4, exp_5).

Tests the semiannual bootstrap, loglinear_df, and build_curve_for_date.
No external network calls are made: all tests use synthetic data.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pandas as pd
import pytest

from empirical.curve_builder import (
    build_semiannual_par_grid,
    bootstrap_semiannual,
    build_curve_for_date,
    loglinear_df,
)

# Quoted tenors as per FRED series (years)
QUOTED_TENORS = [1, 2, 3, 4, 5, 7, 10, 30]

# Synthetic flat rate for reproducible testing
FLAT_RATE = 0.04

# Semiannual maturity grid: 0.5, 1.0, 1.5, …, 30.0 (60 points)
SEMIANNUAL_MATS = np.arange(0.5, 30.5, 0.5)


def make_flat_quoted_rates(rate: float = FLAT_RATE) -> pd.Series:
    """Create a pd.Series of par rates at all quoted tenors."""
    return pd.Series({t: rate for t in QUOTED_TENORS})


def make_upward_quoted_rates() -> pd.Series:
    rates = {1: 0.02, 2: 0.025, 3: 0.030, 4: 0.033,
             5: 0.035, 7: 0.040, 10: 0.045, 30: 0.050}
    return pd.Series(rates)


def make_inverted_quoted_rates() -> pd.Series:
    rates = {1: 0.055, 2: 0.050, 3: 0.045, 4: 0.042,
             5: 0.040, 7: 0.035, 10: 0.030, 30: 0.025}
    return pd.Series(rates)


# ---------------------------------------------------------------------------
# build_semiannual_par_grid
# Returns np.ndarray of shape (60,) — one rate per semiannual maturity node.
# ---------------------------------------------------------------------------

class TestBuildSemiannualParGrid:

    def test_grid_starts_at_half_year(self):
        """First rate corresponds to the 0.5Y node."""
        quoted = make_flat_quoted_rates()
        grid = build_semiannual_par_grid(quoted)
        # grid[0] is the 0.5Y rate; for a flat curve this equals the flat rate
        assert grid[0] == pytest.approx(FLAT_RATE, abs=1e-12)

    def test_grid_ends_at_30_years(self):
        """Last entry covers the 30Y node."""
        quoted = make_flat_quoted_rates()
        grid = build_semiannual_par_grid(quoted)
        assert grid[-1] == pytest.approx(FLAT_RATE, abs=1e-12)

    def test_grid_has_60_nodes(self):
        """0.5, 1.0, 1.5, …, 30.0 → 60 nodes."""
        quoted = make_flat_quoted_rates()
        grid = build_semiannual_par_grid(quoted)
        assert len(grid) == 60

    def test_flat_curve_rates_constant(self):
        """Flat par curve should interpolate to the same rate at every node."""
        quoted = make_flat_quoted_rates(0.04)
        grid = build_semiannual_par_grid(quoted)
        np.testing.assert_allclose(grid, FLAT_RATE, atol=1e-12)

    def test_quoted_nodes_preserved(self):
        """Integer-year quoted nodes must match the original quotes."""
        quoted = make_upward_quoted_rates()
        grid = build_semiannual_par_grid(quoted)
        # Grid index i corresponds to maturity (i+1)*0.5
        for tenor, rate in quoted.items():
            idx = int(tenor * 2) - 1   # 0-based index for maturity=tenor years
            assert grid[idx] == pytest.approx(rate, abs=1e-12)


# ---------------------------------------------------------------------------
# bootstrap_semiannual
# ---------------------------------------------------------------------------

class TestBootstrapSemiannual:

    def test_discount_factors_positive(self):
        quoted = make_upward_quoted_rates()
        grid = build_semiannual_par_grid(quoted)
        discounts, annuities = bootstrap_semiannual(grid)
        assert np.all(discounts > 0)

    def test_discount_factors_below_one(self):
        """Positive rates → D < 1 for all maturities."""
        quoted = make_upward_quoted_rates()
        grid = build_semiannual_par_grid(quoted)
        discounts, _ = bootstrap_semiannual(grid)
        assert np.all(discounts < 1.0)

    def test_annuities_positive_and_increasing(self):
        quoted = make_upward_quoted_rates()
        grid = build_semiannual_par_grid(quoted)
        _, annuities = bootstrap_semiannual(grid)
        assert np.all(annuities > 0)
        assert np.all(np.diff(annuities) > 0)

    def test_par_roundtrip_flat_curve(self):
        """Bootstrap then reconstruct par rates → must match input."""
        quoted = make_flat_quoted_rates()
        grid = build_semiannual_par_grid(quoted)   # np.ndarray shape (60,)
        discounts, annuities = bootstrap_semiannual(grid)

        # Reconstruct: S_n = (1 - D_n) / A_n at each semiannual node
        for idx, (tau, S_n) in enumerate(zip(SEMIANNUAL_MATS, grid)):
            D_n = discounts[idx]
            A_n = annuities[idx]
            S_reconstructed = (1.0 - D_n) / A_n
            assert S_reconstructed == pytest.approx(S_n, abs=1e-10), (
                f"Par roundtrip failed at tau={tau}: {S_reconstructed} vs {S_n}"
            )

    def test_par_roundtrip_upward_curve(self):
        quoted = make_upward_quoted_rates()
        grid = build_semiannual_par_grid(quoted)   # np.ndarray
        discounts, annuities = bootstrap_semiannual(grid)

        for idx, (tau, S_n) in enumerate(zip(SEMIANNUAL_MATS, grid)):
            D_n = discounts[idx]
            A_n = annuities[idx]
            S_reconstructed = (1.0 - D_n) / A_n
            assert S_reconstructed == pytest.approx(S_n, abs=1e-10), (
                f"Par roundtrip failed at tau={tau}"
            )


# ---------------------------------------------------------------------------
# build_curve_for_date
# ---------------------------------------------------------------------------

class TestBuildCurveForDate:

    def test_returns_expected_keys(self):
        quoted = make_flat_quoted_rates()
        curve = build_curve_for_date(quoted)
        assert 'discounts' in curve
        assert 'semiannual_maturities' in curve
        assert 'annuities' in curve
        assert 'par_grid' in curve

    def test_maturities_are_semiannual(self):
        quoted = make_flat_quoted_rates()
        curve = build_curve_for_date(quoted)
        mats = np.array(curve['semiannual_maturities'])
        expected = np.arange(0.5, 30.5, 0.5)
        np.testing.assert_allclose(mats, expected, atol=1e-12)

    def test_discount_factors_positive(self):
        quoted = make_upward_quoted_rates()
        curve = build_curve_for_date(quoted)
        assert np.all(np.array(curve['discounts']) > 0)

    def test_annuities_increasing(self):
        quoted = make_upward_quoted_rates()
        curve = build_curve_for_date(quoted)
        ann = np.array(curve['annuities'])
        assert np.all(np.diff(ann) > 0)


# ---------------------------------------------------------------------------
# loglinear_df
# ---------------------------------------------------------------------------

class TestLoglinearDf:

    def _make_grid(self, rate: float = 0.04):
        """Return (discounts, maturities) for a flat rate curve."""
        maturities = np.arange(0.5, 30.5, 0.5)
        discounts = np.exp(-rate * maturities)
        return discounts, maturities

    def test_zero_tau_returns_one(self):
        discounts, maturities = self._make_grid()
        assert loglinear_df(discounts, maturities, 0.0) == pytest.approx(1.0)

    def test_negative_tau_returns_one(self):
        discounts, maturities = self._make_grid()
        assert loglinear_df(discounts, maturities, -0.5) == pytest.approx(1.0)

    def test_on_grid_node_exact(self):
        rate = 0.04
        discounts, maturities = self._make_grid(rate)
        for tau in [0.5, 1.0, 5.0, 10.0, 30.0]:
            expected = np.exp(-rate * tau)
            got = loglinear_df(discounts, maturities, tau)
            assert got == pytest.approx(expected, rel=1e-12)

    def test_between_grid_nodes(self):
        """Mid-point should give geometric mean of neighboring DFs for flat curve."""
        rate = 0.04
        discounts, maturities = self._make_grid(rate)
        tau = 1.25   # between 1.0 and 1.5
        expected = np.exp(-rate * tau)
        got = loglinear_df(discounts, maturities, tau)
        assert got == pytest.approx(expected, rel=1e-8)

    def test_below_first_node_interpolates_smoothly(self):
        """For tau just below 0.5, the result should be close to D(0.5), not 1.0."""
        rate = 0.04
        discounts, maturities = self._make_grid(rate)
        tau = 0.497   # just below 0.5
        expected = np.exp(-rate * tau)  # for a flat curve, D(tau) = e^{-r*tau}
        got = loglinear_df(discounts, maturities, tau)
        # Should be close to the true value, NOT 1.0
        assert got != pytest.approx(1.0, abs=1e-3), (
            "loglinear_df must not return 1.0 for tau slightly below 0.5"
        )
        assert got == pytest.approx(expected, rel=1e-4)

    def test_extrapolation_beyond_last_node(self):
        """For tau > 30, extrapolation should give a positive discount factor."""
        discounts, maturities = self._make_grid()
        val = loglinear_df(discounts, maturities, 31.0)
        assert val > 0
        assert val < discounts[-1]   # beyond 30Y, D decreases

    def test_discount_factor_between_zero_and_one(self):
        discounts, maturities = self._make_grid()
        for tau in [0.1, 0.25, 0.49, 0.5, 1.0, 5.0, 15.0, 29.9, 30.0]:
            val = loglinear_df(discounts, maturities, tau)
            assert 0 < val <= 1.0, f"D({tau}) = {val} out of (0, 1]"
