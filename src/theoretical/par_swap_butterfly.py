"""
exp_2: Par-swap butterfly in annuity coordinates.

Conventions
-----------
* All coupon / par rates are in decimal form (e.g. 4 % → 0.04).
* The par curve is annual-pay (one coupon per year).
* Index *n* in this module refers to the tenor in full years (1-based), so
  the curve x_curve[0] is the 1-year par rate, x_curve[n-1] is the n-year
  par rate.
"""

import numpy as np


def bootstrap_discount_from_par_annual(
    x_curve: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap annual discount factors and annuities from a par-rate curve.

    Given par rates x_1, …, x_N (decimal, annual-pay) the discount factors
    are obtained recursively from the par-bond pricing equation

        x_n * P_{n-1} + (1 + x_n) * p_n = 1
        =>  p_n = (1 - x_n * P_{n-1}) / (1 + x_n),   P_0 = 0

    The annuity for tenor n is P_n = sum_{i=1}^{n} p_i.

    Parameters
    ----------
    x_curve : np.ndarray, shape (N,)
        Annual par swap rates in decimal.

    Returns
    -------
    discounts : np.ndarray, shape (N,)
        p_1, …, p_N — annual discount factors.
    annuities : np.ndarray, shape (N,)
        P_1, …, P_N — cumulative annuities.
    """
    x_curve = np.asarray(x_curve, dtype=float)
    N = len(x_curve)
    discounts = np.empty(N)
    annuities = np.empty(N)

    cumulative_annuity = 0.0
    for n in range(N):
        x_n = x_curve[n]
        p_n = (1.0 - x_n * cumulative_annuity) / (1.0 + x_n)
        discounts[n] = p_n
        cumulative_annuity += p_n
        annuities[n] = cumulative_annuity

    return discounts, annuities


def annuity_P(discounts: np.ndarray, n: int) -> float:
    """Return the n-year annuity P_n = sum_{i=1}^{n} p_i.

    Parameters
    ----------
    discounts : np.ndarray, shape (N,)
        Discount factors p_1, …, p_N from :func:`bootstrap_discount_from_par_annual`.
    n : int
        Tenor in years (1-based).  Must satisfy 1 <= n <= len(discounts).

    Returns
    -------
    float
        P_n.

    Raises
    ------
    ValueError
        If n is out of the range [1, N].
    """
    N = len(discounts)
    if not (1 <= n <= N):
        raise ValueError(f"n={n} is out of range [1, {N}].")
    return float(np.sum(discounts[:n]))


def shifted_annuity_P(x_curve: np.ndarray, shift: float, n: int) -> float:
    """Compute the n-year annuity P_n(y) under a parallel shift y of par rates.

    The shifted par curve is x_i + y for every i.  The annuity satisfies the
    recursion

        P_0(y) = 0
        P_k(y) = (1 + P_{k-1}(y)) / (1 + x_k + y),   k = 1, …, n

    which follows directly from the par-bond pricing equation applied to the
    shifted curve.

    Parameters
    ----------
    x_curve : np.ndarray, shape (N,)
        Annual par swap rates in decimal (unshifted).
    shift : float
        Parallel shift y in decimal.
    n : int
        Tenor in years (1-based).  Must satisfy 1 <= n <= len(x_curve).

    Returns
    -------
    float
        P_n(y).

    Raises
    ------
    ValueError
        If n is out of [1, N].
    """
    x_curve = np.asarray(x_curve, dtype=float)
    N = len(x_curve)
    if not (1 <= n <= N):
        raise ValueError(f"n={n} is out of range [1, {N}].")

    P_prev = 0.0
    for k in range(1, n + 1):
        x_k = x_curve[k - 1]
        P_prev = (1.0 + P_prev) / (1.0 + x_k + shift)

    return float(P_prev)


def annuity_bfly_weights(
    P1: float, P2: float, P3: float
) -> tuple[float, float, float]:
    """Return annuity-coordinate butterfly weights.

    Given unshifted annuities P_{n1}, P_{n2}, P_{n3} the weights are chosen
    so the portfolio is annuity-neutral:

        lambda1 = P3 - P2   (weight on short-wing tenor n1)
        lambda2 = P3 - P1   (weight on belly tenor n2, subtracted in value)
        lambda3 = P2 - P1   (weight on long-wing tenor n3)

    Parameters
    ----------
    P1 : float   Annuity at short-wing tenor n1.
    P2 : float   Annuity at belly tenor n2.
    P3 : float   Annuity at long-wing tenor n3.

    Returns
    -------
    lambda1, lambda2, lambda3 : float
    """
    lambda1 = P3 - P2
    lambda2 = P3 - P1
    lambda3 = P2 - P1
    return lambda1, lambda2, lambda3


def swap_shift_value(
    x_curve: np.ndarray,
    n1: int,
    n2: int,
    n3: int,
    shift: float,
) -> float:
    """Value of the par-swap butterfly under a parallel par-rate shift *shift*.

    For a receiver-swap butterfly (long wings n1, n3; short belly n2) the
    mark-to-market change when par rates shift uniformly by y is

        V_shift(y) = -y * [lambda1 * P_{n1}(y)
                           + lambda3 * P_{n3}(y)
                           - lambda2 * P_{n2}(y)]

    where lambdas are the annuity butterfly weights computed from the
    *unshifted* annuities (via :func:`annuity_bfly_weights`) and
    P_{ni}(y) are the *shifted* annuities (via :func:`shifted_annuity_P`).

    By the convexity argument in annuity space, V_shift(y) >= 0 for all y,
    with equality at y = 0.

    Parameters
    ----------
    x_curve : np.ndarray, shape (N,)
        Annual par swap rates in decimal.
    n1 : int   Short-wing tenor (years, 1-based).
    n2 : int   Belly tenor.
    n3 : int   Long-wing tenor.  Must satisfy n1 < n2 < n3 <= N.
    shift : float
        Parallel shift y in decimal.

    Returns
    -------
    float
        V_shift(y).
    """
    x_curve = np.asarray(x_curve, dtype=float)
    discounts, annuities = bootstrap_discount_from_par_annual(x_curve)

    P1_unshifted = annuity_P(discounts, n1)
    P2_unshifted = annuity_P(discounts, n2)
    P3_unshifted = annuity_P(discounts, n3)

    lambda1, lambda2, lambda3 = annuity_bfly_weights(
        P1_unshifted, P2_unshifted, P3_unshifted
    )

    P1_shifted = shifted_annuity_P(x_curve, shift, n1)
    P2_shifted = shifted_annuity_P(x_curve, shift, n2)
    P3_shifted = shifted_annuity_P(x_curve, shift, n3)

    bracket = (
        lambda1 * P1_shifted
        + lambda3 * P3_shifted
        - lambda2 * P2_shifted
    )
    return float(-shift * bracket)


def annuity_convexity_measure(
    lambda1: float,
    lambda2: float,
    lambda3: float,
    x1: float,
    x2: float,
    x3: float,
) -> float:
    """Annuity-coordinate convexity measure for the butterfly.

    Computes the weighted combination of par rates using the annuity butterfly
    weights:

        C_annuity = lambda1 * x1 + lambda3 * x3 - lambda2 * x2

    A positive value indicates the fly is priced at a convex point of the
    par curve in annuity coordinates.

    Parameters
    ----------
    lambda1, lambda2, lambda3 : float
        Annuity butterfly weights from :func:`annuity_bfly_weights`.
    x1, x2, x3 : float
        Par swap rates at the short-wing, belly, and long-wing tenors (decimal).

    Returns
    -------
    float
        C_annuity.
    """
    return float(lambda1 * x1 + lambda3 * x3 - lambda2 * x2)


def maturity_bfly_weights(
    T1: float, T2: float, T3: float
) -> tuple[float, float, float]:
    """Return maturity-based (duration-neutral) butterfly weights.

    These weights use only the three tenors and normalise to the belly:

        wt1 = (T3 - T2) / (T3 - T1)   (short-wing weight)
        wt3 = (T2 - T1) / (T3 - T1)   (long-wing weight)
        wt2 = 1.0                       (belly weight, always 1)

    Parameters
    ----------
    T1 : float   Short-wing tenor (years).
    T2 : float   Belly tenor.
    T3 : float   Long-wing tenor.

    Returns
    -------
    wt1, wt3, wt2 : float
        wt1 + wt3 = 1 by construction; wt2 = 1.0.

    Raises
    ------
    ValueError
        If T1 >= T2 or T2 >= T3.
    """
    if not (T1 < T2 < T3):
        raise ValueError(
            f"Tenors must satisfy T1 < T2 < T3; got {T1}, {T2}, {T3}."
        )
    span = T3 - T1
    wt1 = (T3 - T2) / span
    wt3 = (T2 - T1) / span
    wt2 = 1.0
    return wt1, wt3, wt2
