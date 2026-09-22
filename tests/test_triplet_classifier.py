"""Tests for src/empirical/triplet_classifier.py and pnl_calculator.py.

All tests are self-contained with synthetic curve data.
No network calls are made.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import itertools
import numpy as np
import pandas as pd
import pytest

from empirical.curve_builder import build_curve_for_date
from empirical.triplet_classifier import (
    get_all_triplets,
    classify_triplet,
    classify_all_triplets_for_date,
)
from empirical.pnl_calculator import (
    own_instrument_annuity,
    own_instrument_float_leg,
    own_instrument_par_rate,
    butterfly_gross_pnl,
    parallelity_range,
)

QUOTED_TENORS = [1, 2, 3, 4, 5, 7, 10, 30]


def make_curve(rates_dict: dict) -> dict:
    """Build a curve dict from a dict of tenor→rate."""
    series = pd.Series(rates_dict)
    return build_curve_for_date(series)


def flat_curve(rate: float = 0.04) -> dict:
    return make_curve({t: rate for t in QUOTED_TENORS})


def upward_curve() -> dict:
    rates = {1: 0.02, 2: 0.025, 3: 0.03, 4: 0.033,
             5: 0.035, 7: 0.04, 10: 0.045, 30: 0.05}
    return make_curve(rates)


# ---------------------------------------------------------------------------
# get_all_triplets
# ---------------------------------------------------------------------------

class TestGetAllTriplets:

    def test_count_is_56(self):
        triplets = get_all_triplets()
        assert len(triplets) == 56

    def test_all_unique(self):
        triplets = get_all_triplets()
        assert len(triplets) == len(set(triplets))

    def test_strictly_ordered(self):
        triplets = get_all_triplets()
        for T1, T2, T3 in triplets:
            assert T1 < T2 < T3

    def test_from_correct_universe(self):
        triplets = get_all_triplets()
        universe = set(QUOTED_TENORS)
        for T1, T2, T3 in triplets:
            assert T1 in universe
            assert T2 in universe
            assert T3 in universe

    def test_matches_combinations(self):
        """Must equal itertools.combinations of the 8 quoted tenors."""
        expected = list(itertools.combinations(QUOTED_TENORS, 3))
        got = get_all_triplets()
        assert set(got) == set(expected)


# ---------------------------------------------------------------------------
# classify_triplet
# API: classify_triplet(T1, T2, T3, A1, A2, A3, x1, x2, x3) -> dict
# ---------------------------------------------------------------------------

QUOTED_MATURITIES = [1, 2, 3, 4, 5, 7, 10, 30]


def _extract_a_x(curve: dict, T: int) -> tuple:
    """Extract annuity A and par rate x for an integer-year tenor T."""
    annuities = curve['annuities']
    A = annuities[2 * T - 1]     # semiannual grid: index = 2*T − 1 (0-based)
    x = float(curve['par_grid'][2 * T - 1])
    return A, x


class TestClassifyTriplet:

    def test_annuity_spread_type(self):
        curve = upward_curve()
        A1, x1 = _extract_a_x(curve, 1)
        A2, x2 = _extract_a_x(curve, 2)
        A3, x3 = _extract_a_x(curve, 3)
        result = classify_triplet(1, 2, 3, A1, A2, A3, x1, x2, x3)
        assert isinstance(result['B'], float)
        assert isinstance(result['annuity_convex'], bool)

    def test_maturity_spread_type(self):
        curve = upward_curve()
        A1, x1 = _extract_a_x(curve, 1)
        A2, x2 = _extract_a_x(curve, 2)
        A3, x3 = _extract_a_x(curve, 3)
        result = classify_triplet(1, 2, 3, A1, A2, A3, x1, x2, x3)
        assert isinstance(result['B_tilde'], float)
        assert isinstance(result['maturity_convex'], bool)

    def test_weights_sum_to_one(self):
        """Annuity weights w1+w3 must sum to 1."""
        curve = upward_curve()
        for T1, T2, T3 in [(1, 2, 3), (2, 5, 10), (5, 10, 30)]:
            A1, x1 = _extract_a_x(curve, T1)
            A2, x2 = _extract_a_x(curve, T2)
            A3, x3 = _extract_a_x(curve, T3)
            result = classify_triplet(T1, T2, T3, A1, A2, A3, x1, x2, x3)
            assert result['w1'] + result['w3'] == pytest.approx(1.0, abs=1e-14)

    def test_maturity_weights_sum_to_one(self):
        curve = upward_curve()
        for T1, T2, T3 in [(1, 2, 3), (5, 10, 30)]:
            A1, x1 = _extract_a_x(curve, T1)
            A2, x2 = _extract_a_x(curve, T2)
            A3, x3 = _extract_a_x(curve, T3)
            result = classify_triplet(T1, T2, T3, A1, A2, A3, x1, x2, x3)
            assert result['wt1'] + result['wt3'] == pytest.approx(1.0, abs=1e-14)

    def test_annuity_convex_boolean_consistency(self):
        curve = upward_curve()
        A1, x1 = _extract_a_x(curve, 1)
        A2, x2 = _extract_a_x(curve, 2)
        A3, x3 = _extract_a_x(curve, 3)
        result = classify_triplet(1, 2, 3, A1, A2, A3, x1, x2, x3)
        assert result['annuity_convex'] == (result['B'] > 0)

    def test_maturity_convex_boolean_consistency(self):
        curve = upward_curve()
        A1, x1 = _extract_a_x(curve, 1)
        A2, x2 = _extract_a_x(curve, 2)
        A3, x3 = _extract_a_x(curve, 3)
        result = classify_triplet(1, 2, 3, A1, A2, A3, x1, x2, x3)
        assert result['maturity_convex'] == (result['B_tilde'] > 0)


# ---------------------------------------------------------------------------
# classify_all_triplets_for_date
# API: classify_all_triplets_for_date(curve, quoted_rates) -> pd.DataFrame
# ---------------------------------------------------------------------------

class TestClassifyAllTripletsForDate:

    def _make_rates(self, rates_dict: dict) -> pd.Series:
        return pd.Series(rates_dict)

    def test_returns_56_rows(self):
        rates_dict = {1: 0.02, 2: 0.025, 3: 0.03, 4: 0.033,
                      5: 0.035, 7: 0.04, 10: 0.045, 30: 0.05}
        quoted = self._make_rates(rates_dict)
        curve = make_curve(rates_dict)
        df = classify_all_triplets_for_date(curve, quoted)
        assert len(df) == 56

    def test_required_columns_present(self):
        rates_dict = {1: 0.02, 2: 0.025, 3: 0.03, 4: 0.033,
                      5: 0.035, 7: 0.04, 10: 0.045, 30: 0.05}
        quoted = self._make_rates(rates_dict)
        curve = make_curve(rates_dict)
        df = classify_all_triplets_for_date(curve, quoted)
        for col in ['T1', 'T2', 'T3', 'B', 'annuity_convex', 'B_tilde', 'maturity_convex']:
            assert col in df.columns, f"Missing column: {col}"

    def test_flat_curve_spreads_near_zero(self):
        """On a flat par curve all butterfly spreads should be ~0."""
        flat_rate = 0.04
        rates_dict = {t: flat_rate for t in QUOTED_MATURITIES}
        quoted = self._make_rates(rates_dict)
        curve = make_curve(rates_dict)
        df = classify_all_triplets_for_date(curve, quoted)
        np.testing.assert_allclose(df['B'].values, 0.0, atol=1e-10)
        np.testing.assert_allclose(df['B_tilde'].values, 0.0, atol=1e-10)


# ---------------------------------------------------------------------------
# P&L Calculator
# ---------------------------------------------------------------------------

class TestOwnInstrumentAnnuity:

    def test_positive_value(self):
        curve = upward_curve()
        val = own_instrument_annuity(curve, 5.0, 1.0 / 365.25)
        assert val > 0

    def test_decreases_with_h(self):
        """Shorter remaining life → smaller annuity."""
        curve = upward_curve()
        ann_small_h = own_instrument_annuity(curve, 5.0, 0.01)
        ann_large_h = own_instrument_annuity(curve, 5.0, 0.5)
        assert ann_small_h > ann_large_h

    def test_close_to_full_annuity_for_small_h(self):
        """For h → 0, the seasoned annuity ≈ the on-grid par annuity."""
        curve = flat_curve()
        # On-grid 5Y annuity: alpha * sum_{j=1}^{10} D(j*0.5)
        from empirical.curve_builder import loglinear_df
        mats = np.array(curve['semiannual_maturities'])
        discs = np.array(curve['discounts'])
        full_ann = 0.5 * sum(loglinear_df(discs, mats, j * 0.5) for j in range(1, 11))

        seasoned_ann = own_instrument_annuity(curve, 5.0, 1e-6)
        assert seasoned_ann == pytest.approx(full_ann, rel=1e-4)


class TestOwnInstrumentFloatLeg:

    def test_positive_value(self):
        curve = upward_curve()
        val = own_instrument_float_leg(curve, curve, 5.0, 1.0 / 365.25)
        assert val > 0

    def test_less_than_one(self):
        """Floating leg value < 1 for positive rates."""
        curve = upward_curve()
        val = own_instrument_float_leg(curve, curve, 5.0, 0.01)
        assert val < 1.0

    def test_par_swap_inception(self):
        """At h=0 (conceptually), float_leg/annuity should give the par rate."""
        curve = flat_curve(0.04)
        h = 1e-8
        ann = own_instrument_annuity(curve, 5.0, h)
        flt = own_instrument_float_leg(curve, curve, 5.0, h)
        K = own_instrument_par_rate(ann, flt)
        # Should be close to the par rate at 5Y on this flat curve
        assert K == pytest.approx(0.04, abs=0.005)


class TestParallelityRange:

    def test_identical_changes_give_zero(self):
        assert parallelity_range(2.0, 2.0, 2.0) == pytest.approx(0.0)

    def test_known_range(self):
        assert parallelity_range(1.0, 3.0, 5.0) == pytest.approx(4.0)
        assert parallelity_range(-1.0, 0.0, 1.0) == pytest.approx(2.0)

    def test_non_negative(self):
        for a, b, c in [(-1, 0, 1), (2, 3, 4), (-5, -3, -1), (0, 0, 0)]:
            assert parallelity_range(a, b, c) >= 0


class TestButterflyGrossPnl:

    def test_zero_pnl_on_zero_values(self):
        val = butterfly_gross_pnl(0.5, 0.5, 0.0, 0.0, 0.0)
        assert val == pytest.approx(0.0)

    def test_known_value(self):
        # w1=0.4, w3=0.6, V1=100, V2=50, V3=75
        # Pi = 0.4*100 - 50 + 0.6*75 = 40 - 50 + 45 = 35
        val = butterfly_gross_pnl(0.4, 0.6, 100.0, 50.0, 75.0)
        assert val == pytest.approx(35.0)

    def test_positive_when_wings_gain_more_than_belly(self):
        # Receive-fixed fly: wing gains > belly gain → positive P&L
        val = butterfly_gross_pnl(0.5, 0.5, 10.0, 5.0, 10.0)
        assert val > 0


# ---------------------------------------------------------------------------
# Integration: classify → check annuity weights are in (0, 1)
# ---------------------------------------------------------------------------

class TestAnnuityWeightsBounds:

    def test_weights_in_zero_one(self):
        rates_dict = {1: 0.02, 2: 0.025, 3: 0.03, 4: 0.033,
                      5: 0.035, 7: 0.04, 10: 0.045, 30: 0.05}
        quoted = pd.Series(rates_dict)
        curve = make_curve(rates_dict)
        df = classify_all_triplets_for_date(curve, quoted)
        assert (df['w1'] > 0).all(), "w1 must be > 0"
        assert (df['w1'] < 1).all(), "w1 must be < 1"
        assert (df['w3'] > 0).all(), "w3 must be > 0"
        assert (df['w3'] < 1).all(), "w3 must be < 1"
