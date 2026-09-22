"""FRED USD LIBOR swap curve pipeline.

Downloads DSWP series from FRED, builds a complete semiannual par grid via
linear interpolation, bootstraps discount factors and annuities, and provides
log-linear discount-factor interpolation at arbitrary maturities.
"""

import numpy as np
import pandas as pd
import pandas_datareader.data as web

FRED_SERIES = ['DSWP1', 'DSWP2', 'DSWP3', 'DSWP4', 'DSWP5', 'DSWP7', 'DSWP10', 'DSWP30']
QUOTED_MATURITIES = [1, 2, 3, 4, 5, 7, 10, 30]
SEMIANNUAL_MATURITIES = np.arange(0.5, 30.5, 0.5)   # 0.5, 1.0, …, 30.0  (60 points)


def download_fred_libor_swaps(
    start: str = '2000-07-03',
    end: str = '2016-10-28',
) -> pd.DataFrame:
    """Download and clean USD LIBOR swap rates from FRED.

    Returns a DataFrame with integer columns [1,2,3,4,5,7,10,30] in decimal
    (not percent), indexed by date.  Rows containing any NaN are dropped.
    """
    raw = web.DataReader(FRED_SERIES, 'fred', start, end)
    raw.columns = QUOTED_MATURITIES          # rename to integer maturities
    raw = raw / 100.0                        # percent → decimal
    raw = raw.dropna(how='any')
    return raw


def build_semiannual_par_grid(
    quoted_rates: pd.Series,
    quoted_maturities: list = QUOTED_MATURITIES,
) -> np.ndarray:
    """Interpolate par rates onto the semiannual grid 0.5 Y – 30 Y.

    The 0.5 Y node is set equal to the 1 Y quoted rate.  All remaining nodes
    are obtained by linear interpolation in maturity space.

    Parameters
    ----------
    quoted_rates:
        Series indexed by integer maturities in years (values in decimal).
    quoted_maturities:
        Ordered list of integer maturities that appear in *quoted_rates*.

    Returns
    -------
    np.ndarray of shape (60,) covering 0.5, 1.0, …, 30.0 years.
    """
    rates = [quoted_rates[m] for m in quoted_maturities]

    # Anchor: 0.5 Y gets the same rate as the 1 Y node.
    xp = [0.5] + list(quoted_maturities)
    fp = [rates[0]] + rates          # duplicate the 1 Y rate for the 0.5 Y node

    return np.interp(SEMIANNUAL_MATURITIES, xp, fp)


def bootstrap_semiannual(
    par_grid: np.ndarray,
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap discount factors and annuities on the semiannual grid.

    Applies the standard fixed-leg inversion recursion:

        D_n = (1 − S_n · α · Σ_{j<n} D_j) / (1 + S_n · α)
        A_n = α · Σ_{j=1}^{n} D_j

    Parameters
    ----------
    par_grid:
        Array of shape (60,) – par swap rates in decimal on the semiannual grid.
    alpha:
        Period length in years (0.5 for semiannual).

    Returns
    -------
    discounts : np.ndarray, shape (60,)
    annuities : np.ndarray, shape (60,)
    """
    n_nodes = len(par_grid)
    discounts = np.empty(n_nodes)
    annuities = np.empty(n_nodes)

    cumsum_d = 0.0          # Σ_{j=1}^{n-1} D_j, updated after each step
    for n in range(n_nodes):
        s = par_grid[n]
        d = (1.0 - s * alpha * cumsum_d) / (1.0 + s * alpha)
        discounts[n] = d
        cumsum_d += d
        annuities[n] = alpha * cumsum_d

    return discounts, annuities


def build_curve_for_date(quoted_rates: pd.Series) -> dict:
    """Build the complete bootstrapped curve for a single date.

    Parameters
    ----------
    quoted_rates:
        Series indexed by integer maturities [1,2,3,4,5,7,10,30] in decimal.

    Returns
    -------
    dict with keys:
        'par_grid'              – (60,) semiannual par rates
        'discounts'             – (60,) bootstrapped discount factors
        'annuities'             – (60,) bootstrapped annuities
        'semiannual_maturities' – (60,) array [0.5, 1.0, …, 30.0]
    """
    par_grid = build_semiannual_par_grid(quoted_rates)
    discounts, annuities = bootstrap_semiannual(par_grid)
    return {
        'par_grid': par_grid,
        'discounts': discounts,
        'annuities': annuities,
        'semiannual_maturities': SEMIANNUAL_MATURITIES.copy(),
    }


def build_complete_curve_panel(
    start: str = '2000-07-03',
    end: str = '2016-10-28',
) -> tuple[pd.DataFrame, dict]:
    """Build the complete-case daily curve panel over *start* – *end*.

    A date is included only when all eight FRED series are available (complete
    case).  Bootstrapping is applied independently for each date.

    Returns
    -------
    raw_rates : pd.DataFrame
        Columns [1,2,3,4,5,7,10,30] in decimal, indexed by date.
    curves : dict
        Maps each ``pd.Timestamp`` date → curve dict (see *build_curve_for_date*).
    """
    raw_rates = download_fred_libor_swaps(start, end)
    curves: dict = {}
    for date, row in raw_rates.iterrows():
        curves[date] = build_curve_for_date(row)
    return raw_rates, curves


def loglinear_df(
    discounts: np.ndarray,
    maturities: np.ndarray,
    tau: float,
) -> float:
    """Log-linearly interpolate a discount factor at maturity *tau*.

    ``log D`` is treated as piecewise linear in maturity.

    Boundary rules:
    * If ``tau <= maturities[0]`` → return 1.0 (approximation of D(0) = 1).
    * If ``tau >= maturities[-1]`` → extrapolate from the last two grid points.

    Parameters
    ----------
    discounts:
        Bootstrapped discount factors on the semiannual grid (length 60).
    maturities:
        Corresponding maturities in years (length 60).
    tau:
        Target maturity in years.

    Returns
    -------
    float – interpolated (or extrapolated) discount factor.
    """
    if tau <= 0.0:
        return 1.0

    log_d = np.log(discounts)

    if tau < maturities[0]:
        # Log-linearly interpolate between D(0)=1 and the first grid node.
        frac = tau / maturities[0]
        return float(np.exp(frac * log_d[0]))

    if tau >= maturities[-1]:
        # Extrapolate from the last two points.
        t0, t1 = maturities[-2], maturities[-1]
        ld0, ld1 = log_d[-2], log_d[-1]
        slope = (ld1 - ld0) / (t1 - t0)
        return float(np.exp(ld1 + slope * (tau - t1)))

    # Interior interpolation.
    idx = np.searchsorted(maturities, tau, side='right') - 1
    idx = min(idx, len(maturities) - 2)
    t0, t1 = maturities[idx], maturities[idx + 1]
    ld0, ld1 = log_d[idx], log_d[idx + 1]
    frac = (tau - t0) / (t1 - t0)
    return float(np.exp(ld0 + frac * (ld1 - ld0)))
