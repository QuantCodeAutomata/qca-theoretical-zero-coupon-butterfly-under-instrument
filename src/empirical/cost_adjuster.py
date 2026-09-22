"""Transaction-cost adjustment for butterfly P&L.

Applies a benchmark half bid-ask spread to both the entry and exit legs of
an annuity-neutral receive-fixed butterfly and reports net P&L statistics.
"""

import numpy as np
import pandas as pd

from empirical.pnl_calculator import own_instrument_annuity

# Benchmark half bid-ask spread in basis points.
HALF_SPREAD: float = 0.125   # bp


def compute_transaction_costs(
    w1: float,
    w3: float,
    A1: float,
    A2: float,
    A3: float,
    A1_plus: float,
    A2_plus: float,
    A3_plus: float,
) -> tuple[float, float]:
    """Compute entry and exit transaction costs for the butterfly.

    The butterfly is long wing-1 (notional w1), short belly (notional 1), and
    long wing-3 (notional w3).  Transaction costs are proportional to the
    half bid-ask spread times the DV01 of each leg.

        TC_entry = HALF_SPREAD · (|w1|·A1 + A2 + |w3|·A3)
        TC_exit  = HALF_SPREAD · (|w1|·A1_plus + A2_plus + |w3|·A3_plus)

    All annuities are in year units; the result is in bp-year units, consistent
    with *gross_pnl_bp* in the P&L DataFrame.

    Parameters
    ----------
    w1, w3:
        Annuity weights of the wing legs at inception.
    A1, A2, A3:
        Annuities of the three swaps at inception (year units).
    A1_plus, A2_plus, A3_plus:
        Remaining annuities of the three swaps at the horizon date (year units).

    Returns
    -------
    (TC_entry, TC_exit) – both in bp-year units.
    """
    tc_entry = HALF_SPREAD * (abs(w1) * A1 + A2 + abs(w3) * A3)
    tc_exit = HALF_SPREAD * (abs(w1) * A1_plus + A2_plus + abs(w3) * A3_plus)
    return tc_entry, tc_exit


def apply_costs_to_pnl(
    gross: float,
    tc_entry: float,
    tc_exit: float,
) -> tuple[float, float]:
    """Compute net P&L after entry and round-trip transaction costs.

    Parameters
    ----------
    gross:
        Gross P&L in bp-year units.
    tc_entry:
        Entry transaction cost in bp-year units.
    tc_exit:
        Exit transaction cost in bp-year units.

    Returns
    -------
    (entry_net_pnl, round_trip_net_pnl)
        entry_net_pnl     = gross − tc_entry
        round_trip_net_pnl = gross − tc_entry − tc_exit
    """
    entry_net = gross - tc_entry
    round_trip_net = gross - tc_entry - tc_exit
    return entry_net, round_trip_net


def compute_cost_adjusted_pnl(
    pnl_df: pd.DataFrame,
    curves: dict,
) -> pd.DataFrame:
    """Add transaction-cost columns to the P&L DataFrame.

    For each observation the function retrieves:
    * inception annuities A1, A2, A3 from curves at date *t*
      (fresh par-swap annuities at integer maturities T1, T2, T3).
    * remaining annuities A1_plus, A2_plus, A3_plus computed by
      *own_instrument_annuity* using the horizon curve at *t_plus*.

    Added columns:
        TC_entry            – entry transaction cost (bp-year units)
        TC_exit             – exit transaction cost (bp-year units)
        entry_net_pnl       – gross P&L − TC_entry
        round_trip_net_pnl  – gross P&L − TC_entry − TC_exit
        gross_pos           – bool, gross P&L > 0
        entry_net_pos       – bool, entry_net_pnl > 0
        round_trip_net_pos  – bool, round_trip_net_pnl > 0

    Parameters
    ----------
    pnl_df:
        DataFrame returned by *compute_next_obs_pnl*.
    curves:
        Dict mapping ``pd.Timestamp`` → curve dict.

    Returns
    -------
    pd.DataFrame – copy of *pnl_df* with the seven additional columns.
    """
    result = pnl_df.copy()

    tc_entries = np.empty(len(result))
    tc_exits = np.empty(len(result))

    for i, row in enumerate(result.itertuples(index=False)):
        T1, T2, T3 = int(row.T1), int(row.T2), int(row.T3)
        w1, w3 = float(row.w1), float(row.w3)
        h = float(row.h)

        curve_t = curves[row.date]
        curve_plus = curves[row.t_plus]

        # Inception annuities (fresh par swaps on date t).
        A1 = curve_t['annuities'][2 * T1 - 1]
        A2 = curve_t['annuities'][2 * T2 - 1]
        A3 = curve_t['annuities'][2 * T3 - 1]

        # Remaining annuities on horizon date t_plus.
        A1_plus = own_instrument_annuity(curve_plus, T1, h)
        A2_plus = own_instrument_annuity(curve_plus, T2, h)
        A3_plus = own_instrument_annuity(curve_plus, T3, h)

        tc_e, tc_x = compute_transaction_costs(
            w1, w3, A1, A2, A3, A1_plus, A2_plus, A3_plus
        )
        tc_entries[i] = tc_e
        tc_exits[i] = tc_x

    result['TC_entry'] = tc_entries
    result['TC_exit'] = tc_exits

    entry_net = result['gross_pnl_bp'] - result['TC_entry']
    round_trip_net = entry_net - result['TC_exit']

    result['entry_net_pnl'] = entry_net
    result['round_trip_net_pnl'] = round_trip_net
    result['gross_pos'] = result['gross_pnl_bp'] > 0
    result['entry_net_pos'] = entry_net > 0
    result['round_trip_net_pos'] = round_trip_net > 0

    return result


def summarize_cost_adjusted_results(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary-statistics DataFrame for the cost-adjusted P&L.

    Columns in the returned DataFrame:
        gross_pos_rate        – fraction of gross P&L > 0
        entry_net_pos_rate    – fraction of entry-net P&L > 0
        round_trip_pos_rate   – fraction of round-trip-net P&L > 0
        mean_gross_pnl        – mean gross P&L (bp)
        median_gross_pnl      – median gross P&L (bp)
        mean_round_trip_pnl   – mean round-trip-net P&L (bp)
        median_round_trip_pnl – median round-trip-net P&L (bp)
        mean_TC_entry         – mean entry TC (bp)
        mean_TC_exit          – mean exit TC (bp)

    Parameters
    ----------
    df:
        DataFrame returned by *compute_cost_adjusted_pnl*.

    Returns
    -------
    Single-row pd.DataFrame with the statistics above.
    """
    stats = {
        'gross_pos_rate': df['gross_pos'].mean(),
        'entry_net_pos_rate': df['entry_net_pos'].mean(),
        'round_trip_pos_rate': df['round_trip_net_pos'].mean(),
        'mean_gross_pnl': df['gross_pnl_bp'].mean(),
        'median_gross_pnl': df['gross_pnl_bp'].median(),
        'mean_round_trip_pnl': df['round_trip_net_pnl'].mean(),
        'median_round_trip_pnl': df['round_trip_net_pnl'].median(),
        'mean_TC_entry': df['TC_entry'].mean(),
        'mean_TC_exit': df['TC_exit'].mean(),
    }
    return pd.DataFrame([stats])
