"""
exp_1: Zero-coupon butterfly under instrument-based parallel shifts.

All yield / rate parameters must be supplied in decimal form (e.g. 5 % → 0.05).
"""

import numpy as np


def build_zero_butterfly_weights(T1: float, T2: float, T3: float) -> tuple[float, float, float]:
    """Return the instrument-based butterfly weights for a zero-coupon fly.

    The three weights are derived so that the portfolio is cash-neutral at
    the current term structure under a parallel shift.

    Parameters
    ----------
    T1 : float
        Maturity of the short wing (years).  Must satisfy T1 < T2 < T3.
    T2 : float
        Maturity of the belly.
    T3 : float
        Maturity of the long wing.

    Returns
    -------
    lambda1 : float   weight on the T1 bond  (= T3 - T2)
    lambda2 : float   weight on the T2 bond  (= T3 - T1, subtracted in value)
    lambda3 : float   weight on the T3 bond  (= T2 - T1)

    Raises
    ------
    ValueError
        If the strict ordering T1 < T2 < T3 is violated.
    """
    if not (T1 < T2 < T3):
        raise ValueError(f"Maturities must satisfy T1 < T2 < T3; got {T1}, {T2}, {T3}.")

    lambda1 = T3 - T2
    lambda2 = T3 - T1
    lambda3 = T2 - T1
    return lambda1, lambda2, lambda3


def zero_shift_value(T: np.ndarray, y: np.ndarray, a: float) -> float:
    """Value of the zero-coupon butterfly under a parallel shift of rate *a*.

    Under a parallel shift the discount curve is e^{-(y_i + a) T_i}, and the
    instrument-based butterfly value is

        V_shift(a) = lambda1 * e^{-a T1}
                   + lambda3 * e^{-a T3}
                   - lambda2 * e^{-a T2}

    where lambdas = build_zero_butterfly_weights(T1, T2, T3).  By Jensen's
    inequality V_shift(a) >= 0 for all a, with equality at a = 0.

    Parameters
    ----------
    T : np.ndarray, shape (3,)
        Maturities [T1, T2, T3] in years.
    y : np.ndarray, shape (3,)
        Continuously compounded zero rates [y1, y2, y3] in decimal.
    a : float
        Parallel shift in decimal (same units as y).

    Returns
    -------
    float
        V_shift(a).
    """
    T1, T2, T3 = float(T[0]), float(T[1]), float(T[2])
    lambda1, lambda2, lambda3 = build_zero_butterfly_weights(T1, T2, T3)

    return (
        lambda1 * np.exp(-a * T1)
        + lambda3 * np.exp(-a * T3)
        - lambda2 * np.exp(-a * T2)
    )


def zero_holding_value(T: np.ndarray, y: np.ndarray, a: float, h: float) -> float:
    """Value of the zero-coupon butterfly after holding *h* years, then shifting by *a*.

    After holding the portfolio for h years each bond accrues carry e^{y_i h},
    and the remaining (T_i - h) years are discounted at rate a:

        V(a, h) = lambda1 * e^{h y1 - a(T1 - h)}
                + lambda3 * e^{h y3 - a(T3 - h)}
                - lambda2 * e^{h y2 - a(T2 - h)}

    Parameters
    ----------
    T : np.ndarray, shape (3,)
        Maturities [T1, T2, T3] in years.
    y : np.ndarray, shape (3,)
        Continuously compounded zero rates [y1, y2, y3] in decimal.
    a : float
        Parallel shift applied at horizon h, in decimal.
    h : float
        Holding period in years.  Must satisfy 0 < h < T1.

    Returns
    -------
    float
        V(a, h).

    Raises
    ------
    ValueError
        If h is not strictly between 0 and T1.
    """
    T1, T2, T3 = float(T[0]), float(T[1]), float(T[2])
    y1, y2, y3 = float(y[0]), float(y[1]), float(y[2])

    if not (0 < h < T1):
        raise ValueError(f"Holding period h must satisfy 0 < h < T1={T1}; got h={h}.")

    lambda1, lambda2, lambda3 = build_zero_butterfly_weights(T1, T2, T3)

    return (
        lambda1 * np.exp(h * y1 - a * (T1 - h))
        + lambda3 * np.exp(h * y3 - a * (T3 - h))
        - lambda2 * np.exp(h * y2 - a * (T2 - h))
    )


def maturity_convexity_indicator(T: np.ndarray, y: np.ndarray) -> bool:
    """Check whether the yield curve is convex across the butterfly maturities.

    The maturity-coordinate convexity condition is:

        (T3 - T2) * y1 + (T2 - T1) * y3  >=  (T3 - T1) * y2

    Equivalently: the interpolated yield at T2 (linear in maturity) is no
    greater than the actual yield y2, i.e. the curve is concave in yield
    space at T2.  When this holds the butterfly is long convexity.

    Parameters
    ----------
    T : np.ndarray, shape (3,)
        Maturities [T1, T2, T3] in years.
    y : np.ndarray, shape (3,)
        Continuously compounded zero rates [y1, y2, y3] in decimal.

    Returns
    -------
    bool
        True if the convexity condition is satisfied.
    """
    T1, T2, T3 = float(T[0]), float(T[1]), float(T[2])
    y1, y2, y3 = float(y[0]), float(y[1]), float(y[2])
    lhs = (T3 - T2) * y1 + (T2 - T1) * y3
    rhs = (T3 - T1) * y2
    return bool(lhs >= rhs)


def discount_factors(T: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute continuously compounded discount factors for the three maturities.

        pi_i = exp(-T_i * y_i)   for i = 1, 2, 3

    Parameters
    ----------
    T : np.ndarray, shape (3,)
        Maturities [T1, T2, T3] in years.
    y : np.ndarray, shape (3,)
        Continuously compounded zero rates [y1, y2, y3] in decimal.

    Returns
    -------
    np.ndarray, shape (3,)
        Discount factors [pi_1, pi_2, pi_3].
    """
    T = np.asarray(T, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.exp(-T * y)
