"""Next-observation P&L calculator for annuity-convex butterfly triplets.

Computes the mark-to-market P&L of a receive-fixed butterfly between two
consecutive complete-curve dates using the own-instrument valuation framework.
"""

import numpy as np
import pandas as pd

from empirical.curve_builder import loglinear_df


def find_next_complete_date(
    dates: pd.DatetimeIndex,
    t: pd.Timestamp,
) -> pd.Timestamp | None:
    """Return the earliest date in *dates* that strictly follows *t*.

    Parameters
    ----------
    dates:
        Sorted ``DatetimeIndex`` of all complete-curve dates.
    t:
        Reference timestamp.

    Returns
    -------
    The next available date, or ``None`` if *t* is the last date.
    """
    pos = dates.searchsorted(t, side='right')
    if pos >= len(dates):
        return None
    return dates[pos]


def own_instrument_annuity(
    curve_plus: dict,
    Ti: float,
    h: float,
    alpha: float = 0.5,
) -> float:
    """Remaining fixed-leg annuity for the original swap after holding *h* years.

    Payment dates of the original swap are j·α for j = 1, …, 2·Ti.  Only
    those with remaining time τ_j = j·α − h > 0 contribute.

        A_{i,+} = α · Σ_{j : τ_j > 0} D_+(τ_j)

    Parameters
    ----------
    curve_plus:
        Curve dict at the horizon date t + h.
    Ti:
        Original swap maturity in years.
    h:
        Holding period in years.
    alpha:
        Payment interval (0.5 for semiannual).

    Returns
    -------
    float – annuity in years.
    """
    discounts = curve_plus['discounts']
    maturities = curve_plus['semiannual_maturities']
    n_payments = int(round(2 * Ti))       # total number of semiannual coupons
    annuity = 0.0
    for j in range(1, n_payments + 1):
        tau_j = j * alpha - h
        if tau_j > 0:
            annuity += alpha * loglinear_df(discounts, maturities, tau_j)
    return annuity


def own_instrument_float_leg(
    curve_t: dict,
    curve_plus: dict,
    Ti: float,
    h: float,
    delta_f: float = 0.25,
) -> float:
    """Remaining floating-leg value after holding *h* years.

    At inception the next LIBOR reset is at δ_f (typically 0.25 years).
    The replication formula is:

        F_{i,+} = D_+(δ_f − h) / D_t(δ_f) − D_+(Ti − h)

    If δ_f − h ≤ 0 (the first reset has already passed), the approximation

        F_{i,+} ≈ 1 − D_+(Ti − h)

    is used instead.

    Parameters
    ----------
    curve_t:
        Curve dict at inception date t.
    curve_plus:
        Curve dict at the horizon date t + h.
    Ti:
        Original swap maturity in years.
    h:
        Holding period in years.
    delta_f:
        Time to the first LIBOR reset from inception (default 0.25 y = 3 m).

    Returns
    -------
    float – floating-leg value (per unit notional).
    """
    d_plus = curve_plus['discounts']
    m_plus = curve_plus['semiannual_maturities']

    d_Ti_minus_h = loglinear_df(d_plus, m_plus, Ti - h)

    if delta_f - h <= 0:
        return 1.0 - d_Ti_minus_h

    d_t = curve_t['discounts']
    m_t = curve_t['semiannual_maturities']
    D_t_delta_f = loglinear_df(d_t, m_t, delta_f)
    D_plus_delta_f_minus_h = loglinear_df(d_plus, m_plus, delta_f - h)

    return D_plus_delta_f_minus_h / D_t_delta_f - d_Ti_minus_h


def own_instrument_par_rate(A_plus: float, F_plus: float) -> float:
    """Break-even (par) rate of the seasoned swap at the horizon.

        K_{i,+} = F_{i,+} / A_{i,+}

    Parameters
    ----------
    A_plus:
        Remaining fixed-leg annuity.
    F_plus:
        Remaining floating-leg value.

    Returns
    -------
    float – break-even rate in decimal.
    """
    return F_plus / A_plus


def butterfly_gross_pnl(
    w1: float,
    w3: float,
    V1: float,
    V2: float,
    V3: float,
) -> float:
    """Gross P&L of the receive-fixed butterfly (per unit belly notional).

        Π_gross = w1·V1 − V2 + w3·V3

    where  V_i = A_{i,+} · (K_i − K_{i,+})  is the mark-to-market value of
    the receive-fixed swap entered at K_i and revalued at K_{i,+}.

    Parameters
    ----------
    w1, w3:
        Annuity weights for the wing legs.
    V1, V2, V3:
        Mark-to-market values of the three swaps (decimal-year units).

    Returns
    -------
    float – gross P&L in decimal-year units (multiply by 10 000 for bp).
    """
    return w1 * V1 - V2 + w3 * V3


def parallelity_range(
    delta_K1: float,
    delta_K2: float,
    delta_K3: float,
) -> float:
    """Range of parallel rate moves across the three legs (in bp).

        R_+ = max(ΔK1, ΔK2, ΔK3) − min(ΔK1, ΔK2, ΔK3)

    Parameters
    ----------
    delta_K1, delta_K2, delta_K3:
        Rate changes K_{i,+} − K_i in **basis points** (decimal × 10 000).

    Returns
    -------
    float – range in basis points.
    """
    return max(delta_K1, delta_K2, delta_K3) - min(delta_K1, delta_K2, delta_K3)


def compute_next_obs_pnl(
    triplet_panel: pd.DataFrame,
    raw_rates: pd.DataFrame,
    curves: dict,
) -> pd.DataFrame:
    """Compute next-observation P&L for all annuity-convex triplets.

    For each annuity-convex (date, triplet) observation, the function finds the
    next complete-curve date t_plus and computes the mark-to-market P&L of the
    receive-fixed butterfly entered at par on date *t* and revalued on *t_plus*.

    Parameters
    ----------
    triplet_panel:
        Panel returned by *build_triplet_panel*.
    raw_rates:
        DataFrame of quoted par rates (decimal) indexed by date.
    curves:
        Dict mapping ``pd.Timestamp`` → curve dict.

    Returns
    -------
    pd.DataFrame with columns:
        date, t_plus, T1, T2, T3, h,
        w1, w3,
        K1, K2, K3,
        K1_plus, K2_plus, K3_plus,
        V1, V2, V3,
        gross_pnl_bp,
        delta_K1_bp, delta_K2_bp, delta_K3_bp,
        R_plus_bp,
        within_010bp, within_025bp, within_050bp,
        regime.
    """
    convex_panel = triplet_panel[triplet_panel['annuity_convex']].copy()

    all_dates = pd.DatetimeIndex(sorted(curves.keys()))
    rows = []

    # Group by date so we only call find_next_complete_date once per date.
    for date, grp in convex_panel.groupby('date'):
        t_plus = find_next_complete_date(all_dates, date)
        if t_plus is None:
            continue

        curve_t = curves[date]
        curve_plus = curves[t_plus]
        h = (t_plus - date).days / 365.25

        for _, obs in grp.iterrows():
            T1, T2, T3 = int(obs['T1']), int(obs['T2']), int(obs['T3'])
            w1, w3 = float(obs['w1']), float(obs['w3'])
            regime = obs['regime']

            K1 = float(raw_rates.loc[date, T1])
            K2 = float(raw_rates.loc[date, T2])
            K3 = float(raw_rates.loc[date, T3])

            A1_plus = own_instrument_annuity(curve_plus, T1, h)
            A2_plus = own_instrument_annuity(curve_plus, T2, h)
            A3_plus = own_instrument_annuity(curve_plus, T3, h)

            F1_plus = own_instrument_float_leg(curve_t, curve_plus, T1, h)
            F2_plus = own_instrument_float_leg(curve_t, curve_plus, T2, h)
            F3_plus = own_instrument_float_leg(curve_t, curve_plus, T3, h)

            K1_plus = own_instrument_par_rate(A1_plus, F1_plus)
            K2_plus = own_instrument_par_rate(A2_plus, F2_plus)
            K3_plus = own_instrument_par_rate(A3_plus, F3_plus)

            V1 = A1_plus * (K1 - K1_plus)
            V2 = A2_plus * (K2 - K2_plus)
            V3 = A3_plus * (K3 - K3_plus)

            gross = butterfly_gross_pnl(w1, w3, V1, V2, V3)
            gross_pnl_bp = gross * 1e4

            dK1_bp = (K1_plus - K1) * 1e4
            dK2_bp = (K2_plus - K2) * 1e4
            dK3_bp = (K3_plus - K3) * 1e4
            R_plus_bp = parallelity_range(dK1_bp, dK2_bp, dK3_bp)

            rows.append({
                'date': date,
                't_plus': t_plus,
                'T1': T1,
                'T2': T2,
                'T3': T3,
                'h': h,
                'w1': w1,
                'w3': w3,
                'K1': K1,
                'K2': K2,
                'K3': K3,
                'K1_plus': K1_plus,
                'K2_plus': K2_plus,
                'K3_plus': K3_plus,
                'V1': V1,
                'V2': V2,
                'V3': V3,
                'gross_pnl_bp': gross_pnl_bp,
                'delta_K1_bp': dK1_bp,
                'delta_K2_bp': dK2_bp,
                'delta_K3_bp': dK3_bp,
                'R_plus_bp': R_plus_bp,
                'within_010bp': R_plus_bp <= 0.10,
                'within_025bp': R_plus_bp <= 0.25,
                'within_050bp': R_plus_bp <= 0.50,
                'regime': regime,
            })

    return pd.DataFrame(rows)
