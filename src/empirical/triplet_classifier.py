"""Butterfly triplet classification module.

For every combination of three quoted swap maturities this module computes:
* annuity-weighted butterfly spread B
* maturity-weighted butterfly spread B̃

and classifies each observation as convex/concave under each weighting scheme.
"""

import itertools

import numpy as np
import pandas as pd

QUOTED_MATURITIES = [1, 2, 3, 4, 5, 7, 10, 30]
ALL_TRIPLETS: list[tuple] = list(itertools.combinations(QUOTED_MATURITIES, 3))


def get_all_triplets() -> list[tuple]:
    """Return all 56 three-maturity combinations from [1,2,3,4,5,7,10,30].

    Each triplet is an ordered tuple (T1, T2, T3) with T1 < T2 < T3.
    """
    return list(itertools.combinations(QUOTED_MATURITIES, 3))


def classify_triplet(
    T1: float,
    T2: float,
    T3: float,
    A1: float,
    A2: float,
    A3: float,
    x1: float,
    x2: float,
    x3: float,
) -> dict:
    """Compute annuity-coordinate and maturity-coordinate butterfly spreads.

    Annuity weighting (duration-neutral):
        w1  = (A3 − A2) / (A3 − A1)
        w3  = (A2 − A1) / (A3 − A1)
        B   = w1·x1 + w3·x3 − x2

    Maturity weighting (linear interpolation):
        wt1 = (T3 − T2) / (T3 − T1)
        wt3 = (T2 − T1) / (T3 − T1)
        B̃  = wt1·x1 + wt3·x3 − x2

    Parameters
    ----------
    T1, T2, T3 : float
        Wing and belly maturities in years (T1 < T2 < T3).
    A1, A2, A3 : float
        Bootstrapped annuities at T1, T2, T3 respectively.
    x1, x2, x3 : float
        Par swap rates at T1, T2, T3 in decimal.

    Returns
    -------
    dict with keys:
        w1, w3          – annuity weights
        B               – annuity-coord butterfly spread (decimal)
        wt1, wt3        – maturity weights
        B_tilde         – maturity-coord butterfly spread (decimal)
        annuity_convex  – bool, True if B > 0
        maturity_convex – bool, True if B_tilde > 0
        disagree        – bool, True if the two convexity flags differ
    """
    denom_a = A3 - A1
    w1 = (A3 - A2) / denom_a
    w3 = (A2 - A1) / denom_a
    B = w1 * x1 + w3 * x3 - x2

    denom_t = T3 - T1
    wt1 = (T3 - T2) / denom_t
    wt3 = (T2 - T1) / denom_t
    B_tilde = wt1 * x1 + wt3 * x3 - x2

    annuity_convex = bool(B > 0)
    maturity_convex = bool(B_tilde > 0)

    return {
        'w1': w1,
        'w3': w3,
        'B': B,
        'wt1': wt1,
        'wt3': wt3,
        'B_tilde': B_tilde,
        'annuity_convex': annuity_convex,
        'maturity_convex': maturity_convex,
        'disagree': annuity_convex != maturity_convex,
    }


def classify_all_triplets_for_date(
    curve: dict,
    quoted_rates: pd.Series,
    quoted_maturities: list = QUOTED_MATURITIES,
) -> pd.DataFrame:
    """Classify all 56 triplets for a single date.

    The annuity for a quoted maturity T (integer years) is retrieved from
    ``curve['annuities']`` at index ``2*T − 1`` (0-based), which corresponds
    to the semiannual grid point at T years.

    Parameters
    ----------
    curve:
        Curve dict returned by *build_curve_for_date*.
    quoted_rates:
        Series indexed by integer maturities [1,2,3,4,5,7,10,30] in decimal.
    quoted_maturities:
        List of integer maturities to use.

    Returns
    -------
    pd.DataFrame with one row per triplet and columns:
        T1, T2, T3, w1, w3, B, wt1, wt3, B_tilde,
        annuity_convex, maturity_convex, disagree.
    """
    annuities = curve['annuities']

    # Pre-build lookup: maturity → (annuity, par rate)
    mat_to_annuity = {T: annuities[2 * T - 1] for T in quoted_maturities}
    mat_to_rate = {T: float(quoted_rates[T]) for T in quoted_maturities}

    rows = []
    for T1, T2, T3 in ALL_TRIPLETS:
        A1 = mat_to_annuity[T1]
        A2 = mat_to_annuity[T2]
        A3 = mat_to_annuity[T3]
        x1 = mat_to_rate[T1]
        x2 = mat_to_rate[T2]
        x3 = mat_to_rate[T3]

        result = classify_triplet(T1, T2, T3, A1, A2, A3, x1, x2, x3)
        rows.append({'T1': T1, 'T2': T2, 'T3': T3, **result})

    return pd.DataFrame(rows)


def build_triplet_panel(
    raw_rates: pd.DataFrame,
    curves: dict,
) -> pd.DataFrame:
    """Build the full (date × triplet) panel with butterfly classifications.

    Parameters
    ----------
    raw_rates:
        DataFrame returned by *download_fred_libor_swaps* (columns are integer
        maturities, values in decimal).
    curves:
        Dict mapping ``pd.Timestamp`` → curve dict.

    Returns
    -------
    pd.DataFrame with columns:
        date, T1, T2, T3, w1, w3, B, wt1, wt3, B_tilde,
        annuity_convex, maturity_convex, disagree, regime.

    Regime labels:
        'pre_crisis'   year < 2008
        'crisis'       2008 ≤ year ≤ 2009
        'post_crisis'  year ≥ 2010
    """
    chunks = []
    for date in raw_rates.index:
        if date not in curves:
            continue
        df_date = classify_all_triplets_for_date(curves[date], raw_rates.loc[date])
        df_date['date'] = date
        chunks.append(df_date)

    panel = pd.concat(chunks, ignore_index=True)

    # Assign regime
    year = pd.DatetimeIndex(panel['date']).year
    panel['regime'] = np.where(
        year < 2008, 'pre_crisis',
        np.where(year <= 2009, 'crisis', 'post_crisis'),
    )
    return panel


def compute_shape_statistics(triplet_panel: pd.DataFrame) -> dict:
    """Compute butterfly shape frequency statistics overall and by regime.

    Parameters
    ----------
    triplet_panel:
        Panel returned by *build_triplet_panel*.

    Returns
    -------
    dict with keys:
        'overall'  – pd.DataFrame indexed by (T1,T2,T3) with columns
                     annuity_convex_freq, maturity_convex_freq, disagree_freq.
        'by_regime' – same structure but with additional 'regime' column /
                      multi-index level.
    """
    groupby_cols = ['T1', 'T2', 'T3']

    def _agg(df: pd.DataFrame) -> pd.DataFrame:
        return df.groupby(groupby_cols)[
            ['annuity_convex', 'maturity_convex', 'disagree']
        ].mean().rename(
            columns={
                'annuity_convex': 'annuity_convex_freq',
                'maturity_convex': 'maturity_convex_freq',
                'disagree': 'disagree_freq',
            }
        )

    overall = _agg(triplet_panel)

    by_regime_parts = []
    for regime, grp in triplet_panel.groupby('regime'):
        agg = _agg(grp).reset_index()
        agg['regime'] = regime
        by_regime_parts.append(agg)
    by_regime = pd.concat(by_regime_parts, ignore_index=True).set_index(
        groupby_cols + ['regime']
    )

    return {'overall': overall, 'by_regime': by_regime}
