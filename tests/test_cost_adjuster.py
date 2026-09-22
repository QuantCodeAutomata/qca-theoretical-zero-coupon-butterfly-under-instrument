"""Tests for src/empirical/cost_adjuster.py (exp_5).

Tests the transaction-cost model using synthetic P&L inputs.
No network calls are made.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pandas as pd
import pytest

from empirical.cost_adjuster import (
    compute_transaction_costs,
    apply_costs_to_pnl,
)

HALF_SPREAD = 0.125   # 0.125 bp — paper's benchmark


# ---------------------------------------------------------------------------
# compute_transaction_costs
# ---------------------------------------------------------------------------

class TestComputeTransactionCosts:

    def test_returns_two_positive_values(self):
        tc_entry, tc_exit = compute_transaction_costs(
            0.5, 0.5, 4.5, 5.0, 4.5, 4.4, 4.9, 4.4
        )
        assert tc_entry > 0
        assert tc_exit > 0

    def test_formula_entry(self):
        """TC_entry = 0.125 * (|w1|*A1 + A2 + |w3|*A3)"""
        w1, w3 = 0.4, 0.6
        A1, A2, A3 = 4.0, 5.0, 4.0
        A1p, A2p, A3p = 3.9, 4.9, 3.9
        tc_entry, _ = compute_transaction_costs(w1, w3, A1, A2, A3, A1p, A2p, A3p)
        expected = HALF_SPREAD * (abs(w1) * A1 + A2 + abs(w3) * A3)
        assert tc_entry == pytest.approx(expected, rel=1e-12)

    def test_formula_exit(self):
        w1, w3 = 0.4, 0.6
        A1, A2, A3 = 4.0, 5.0, 4.0
        A1p, A2p, A3p = 3.9, 4.9, 3.9
        _, tc_exit = compute_transaction_costs(w1, w3, A1, A2, A3, A1p, A2p, A3p)
        expected = HALF_SPREAD * (abs(w1) * A1p + A2p + abs(w3) * A3p)
        assert tc_exit == pytest.approx(expected, rel=1e-12)

    def test_exit_less_than_entry_for_shorter_remaining(self):
        """After 1 day, remaining annuities < inception annuities → TC_exit < TC_entry."""
        w1, w3 = 0.5, 0.5
        A1, A2, A3 = 5.0, 6.0, 5.0
        A1p, A2p, A3p = 4.99, 5.99, 4.99    # slightly shorter remaining life
        tc_entry, tc_exit = compute_transaction_costs(w1, w3, A1, A2, A3, A1p, A2p, A3p)
        assert tc_exit < tc_entry

    def test_symmetry_equal_wings(self):
        """Equal symmetric wings: formula is symmetric in wing order."""
        w1, w3 = 0.5, 0.5
        A1, A2, A3 = 4.5, 5.5, 4.5
        A1p, A2p, A3p = 4.4, 5.4, 4.4
        tc_entry, tc_exit = compute_transaction_costs(w1, w3, A1, A2, A3, A1p, A2p, A3p)
        tc_entry2, tc_exit2 = compute_transaction_costs(w3, w1, A3, A2, A1, A3p, A2p, A1p)
        assert tc_entry == pytest.approx(tc_entry2)
        assert tc_exit == pytest.approx(tc_exit2)

    def test_zero_annuities_gives_zero_cost(self):
        """Edge case: annuities = 0 → TC = 0."""
        tc_entry, tc_exit = compute_transaction_costs(0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        assert tc_entry == pytest.approx(0.0)
        assert tc_exit == pytest.approx(0.0)

    def test_known_numerical_value(self):
        """
        Paper benchmark: 0.125 bp half-spread.
        w1=w3=0.5, A1=A3=4.5, A2=5.0 → TC_entry = 0.125*(0.5*4.5 + 5.0 + 0.5*4.5)
                                                   = 0.125*(2.25+5.0+2.25) = 0.125*9.5 = 1.1875
        """
        tc_entry, _ = compute_transaction_costs(0.5, 0.5, 4.5, 5.0, 4.5, 4.0, 4.9, 4.0)
        expected = 0.125 * (0.5 * 4.5 + 5.0 + 0.5 * 4.5)
        assert tc_entry == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------------------------------------
# apply_costs_to_pnl
# ---------------------------------------------------------------------------

class TestApplyCostsToPnl:

    def test_entry_net_formula(self):
        gross = 2.0
        tc_entry = 1.0
        tc_exit = 0.5
        entry_net, _ = apply_costs_to_pnl(gross, tc_entry, tc_exit)
        assert entry_net == pytest.approx(gross - tc_entry)

    def test_round_trip_net_formula(self):
        gross = 2.0
        tc_entry = 1.0
        tc_exit = 0.5
        _, round_trip = apply_costs_to_pnl(gross, tc_entry, tc_exit)
        assert round_trip == pytest.approx(gross - tc_entry - tc_exit)

    def test_round_trip_leq_entry_net(self):
        for gross in [-2.0, 0.0, 2.0, 5.0]:
            entry_net, round_trip = apply_costs_to_pnl(gross, 1.0, 0.5)
            assert round_trip <= entry_net

    def test_zero_costs_preserves_gross(self):
        gross = 3.14
        entry_net, round_trip = apply_costs_to_pnl(gross, 0.0, 0.0)
        assert entry_net == pytest.approx(gross)
        assert round_trip == pytest.approx(gross)

    def test_gross_positive_but_net_negative(self):
        """High costs can make net negative even if gross is positive."""
        gross = 0.5
        entry_net, round_trip = apply_costs_to_pnl(gross, 1.0, 1.0)
        assert entry_net < 0
        assert round_trip < 0

    def test_known_values(self):
        """Verify exact arithmetic."""
        gross = 3.0
        tc_entry = 1.2
        tc_exit = 0.8
        entry_net, round_trip = apply_costs_to_pnl(gross, tc_entry, tc_exit)
        assert entry_net == pytest.approx(1.8, abs=1e-15)
        assert round_trip == pytest.approx(1.0, abs=1e-15)


# ---------------------------------------------------------------------------
# Statistical properties matching paper targets
# ---------------------------------------------------------------------------

class TestPaperStatisticalTargets:
    """Lightweight sanity checks that cost values remain in paper-consistent ballparks."""

    def test_round_trip_cost_is_material(self):
        """
        For a typical butterfly with belly annuity ~4 years and wing annuities ~4.5,
        the round-trip cost at 0.125 bp half-spread should be roughly 1–2 bp-years.
        """
        w1, w3 = 0.5, 0.5
        A1 = A3 = 4.5
        A2 = 5.0
        A1p = A3p = 4.48
        A2p = 4.98
        tc_entry, tc_exit = compute_transaction_costs(w1, w3, A1, A2, A3, A1p, A2p, A3p)
        round_trip_total = tc_entry + tc_exit
        # Should be in the range of 1 to 3 bp-years for these typical annuities
        assert 0.5 < round_trip_total < 5.0, (
            f"Round-trip cost {round_trip_total:.3f} outside expected range [0.5, 5.0]"
        )

    def test_cost_exceeds_small_gross_pnl(self):
        """
        Paper shows mean gross ~0.137 bp-value vs mean round-trip net ~-1.593.
        A small gross P&L is overwhelmed by transaction costs.
        """
        gross = 0.137   # paper mean gross P&L
        w1, w3 = 0.5, 0.5
        A1 = A3 = 4.5
        A2 = 5.0
        A1p = A3p = 4.48
        A2p = 4.98
        tc_entry, tc_exit = compute_transaction_costs(w1, w3, A1, A2, A3, A1p, A2p, A3p)
        _, round_trip = apply_costs_to_pnl(gross, tc_entry, tc_exit)
        assert round_trip < 0, (
            "Round-trip net must be negative for a small gross P&L with benchmark costs."
        )
