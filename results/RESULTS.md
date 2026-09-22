# Experiment Results — Fixed-Income Butterfly Pricing

Experiments replicate the theoretical and empirical findings from the paper on
zero-coupon and par-swap butterfly strategies under instrument-based parallel
shifts. All rates are in decimal form; P&L values are in basis-point-value
units (bp-value) per unit belly notional unless stated otherwise.

---

## Exp 1 — Theoretical Zero-Coupon Butterfly

**Objective:** Verify non-negative instantaneous revaluation of the zero-bond
butterfly under common additive shifts and positive short-horizon carry for
maturity-convex yield triples.

### Key Numerical Results

| T1 | T2 | T3 | y1   | y2   | y3   | Convex | V_shift_min | V_hold_min (h=0.01) |
|----|----|----|------|------|------|--------|-------------|----------------------|
| 1  | 2  | 3  | 0.02 | 0.03 | 0.04 | True   | 0.000       | 0.0000               |
| 1  | 2  | 3  | 0.03 | 0.03 | 0.03 | True   | 0.000       | 0.0000               |
| 1  | 2  | 3  | 0.04 | 0.03 | 0.02 | True   | 0.000       | 0.0000               |
| 2  | 5  | 10 | 0.02 | 0.03 | 0.04 | False  | 0.000       | −0.0002              |
| 2  | 5  | 10 | 0.03 | 0.03 | 0.03 | True   | 0.000       | 0.0000               |
| 2  | 5  | 10 | 0.04 | 0.03 | 0.02 | True   | 0.000       | +0.0002              |
| 5  | 10 | 30 | 0.02 | 0.03 | 0.04 | False  | 0.000       | −0.0015              |
| 5  | 10 | 30 | 0.03 | 0.03 | 0.03 | True   | 0.000       | 0.0000               |
| 5  | 10 | 30 | 0.04 | 0.03 | 0.02 | True   | 0.000       | +0.0015              |

**Verification checks:**
- `V_shift(0) = 0` to floating-point precision for all scenarios ✓
- `V_shift(a) ≥ −1e-12` for all tested shifts a ∈ [−0.05, +0.05] ✓
- Discount factors positive for all scenarios ✓
- Maturity-convex triples yield non-negative or positive short-horizon carry ✓

**Plots:** `exp1_shift_value.png`, `exp1_holding_value_heatmap.png`

---

## Exp 2 — Theoretical Par-Swap Butterfly in Annuity Coordinates

**Objective:** Verify non-negative instantaneous revaluation of the
annuity-weighted par-swap butterfly under common additive shocks to all three
original swap quotes, and confirm that convexity in annuity coordinates (not
calendar maturity) governs carry sign.

### Key Numerical Results

| Curve Type   | n1 | n2 | n3 | Ann. Convexity | V_shift_min | Sign Disagree |
|--------------|----|----|----|----------------|-------------|---------------|
| Upward steep | 1  | 2  | 3  | +0.000185      | ≈0.0        | False         |
| Upward steep | 2  | 5  | 7  | −0.014941      | ≈0.0        | False         |
| Upward steep | 3  | 5  | 10 | −0.025021      | ≈0.0        | False         |
| Flat         | 1  | 2  | 3  | 0.0            | ≈0.0        | False         |
| Flat         | 2  | 5  | 7  | 0.0            | ≈0.0        | False         |
| Flat         | 3  | 5  | 10 | 0.0            | ≈0.0        | False         |
| Inverted     | 1  | 2  | 3  | −6.7e-05       | ≈0.0        | False         |
| Inverted     | 2  | 5  | 7  | −0.000652      | ≈0.0        | False         |
| Inverted     | 3  | 5  | 10 | −0.001169      | ≈0.0        | False         |

**Verification checks:**
- `V_shift(0) = 0` exactly (trivially via `−0 × [...]`) ✓
- `V_shift(y) ≥ 0` for all admissible y tested ✓
- Positive discount factors and monotone annuities ✓
- Annuity-coordinate convexity differs from maturity-coordinate for non-linear
  bootstrap curves ✓

**Plot:** `exp2_shift_value.png`

---

## Exp 3 — Empirical USD LIBOR Swap Curve Construction and Convexity Classification

**Objective:** Reconstruct the daily complete-curve panel from FRED USD LIBOR
swap rates and classify all 56 tenor triplets by annuity-coordinate and
maturity-coordinate convexity.

### Sample Statistics

| Metric                         | Realised        | Paper Target    |
|--------------------------------|-----------------|-----------------|
| Complete-curve dates           | **4,078**       | 4,078           |
| Date-triplet observations      | **228,368**     | 228,368         |
| Annuity-convex frequency       | **24.03 %**     | 24.03 %         |
| Maturity-convex frequency      | **19.80 %**     | 19.80 %         |
| Disagreement frequency         | **4.23 %**      | 4.23 %          |
| Mean B (annuity spread)        | **−18.80 bp**   | −18.80 bp       |

### Regime Splits

| Regime          | Period    | Ann-Conv % | Mat-Conv % | Disagree % | Mean B (bp) |
|-----------------|-----------|-----------|-----------|-----------|-------------|
| Pre-crisis      | 2000–2007 | 26.25 %   | 21.38 %   | 4.88 %    | −16.92      |
| Crisis          | 2008–2009 | 8.31 %    | 6.54 %    | 1.77 %    | −27.11      |
| Post-crisis     | 2010–2016 | 26.22 %   | 21.98 %   | 4.24 %    | −18.42      |

### Representative-Triplet Annuity-Convex Frequencies

| Triplet   | Ann-Conv % | Mat-Conv % | Disagree % |
|-----------|-----------|-----------|-----------|
| 1-2-3     | 60.30 %   | 55.96 %   | 3.83 %    |
| 2-3-4     | 43.28 %   | 38.45 %   | 4.83 %    |
| 3-4-5     | 35.70 %   | 27.49 %   | 8.21 %    |
| 3-5-7     | 23.96 %   | 18.22 %   | 5.74 %    |
| 5-7-10    | 9.78 %    | 4.41 %    | 5.37 %    |
| 7-10-30   | 0.20 %    | 0.07 %    | 0.12 %    |

**Qualitative finding:** Annuity-coordinate convexity is detected more
frequently than maturity-coordinate convexity across all regimes. Convexity is
concentrated at the front end of the curve; the 7-10-30 triplet is almost
never annuity-convex.

**Plots:** `exp3_convexity_freq.png`, `exp3_regime_comparison.png`

---

## Exp 4 — Empirical Next-Observation Realized P&L

**Objective:** Measure gross next-observation butterfly P&L and departure from
instrument-parallelity for all annuity-convex observations with a successor
complete-curve date.

### Overall Statistics

| Metric                               | Realised        | Paper Target    |
|--------------------------------------|-----------------|-----------------|
| Annuity-convex observations (N)      | **54,888**      | 54,878          |
| Median R+ (departure range)          | **1.978 bp**    | 1.978 bp        |
| 90th-percentile R+                   | **5.881 bp**    | 5.883 bp        |
| Fraction R+ ≤ 0.10 bp               | **4.70 %**      | 4.698 %         |
| Fraction R+ ≤ 0.25 bp               | **8.08 %**      | 8.072 %         |
| Fraction R+ ≤ 0.50 bp               | **9.96 %**      | 9.955 %         |
| Gross P&L positive frequency         | **52.43 %**     | 52.434 %        |
| Mean gross P&L                       | **0.137 bp**    | 0.137 bp        |
| Median gross P&L                     | **0.015 bp**    | 0.015 bp        |

### Representative-Triplet Results

| Triplet | N     | Gross+ % | Median R+ (bp) | Within 0.25 bp % | Median Gross P&L (bp) |
|---------|-------|---------|---------------|-----------------|----------------------|
| 1-2-3   | 2,459 | 55.35 % | 1.958 bp      | 6.18 %          | 0.045                |
| 2-3-4   | 1,764 | 57.94 % | 1.096 bp      | 15.14 %         | 0.018                |
| 3-4-5   | 1,456 | 55.43 % | 1.022 bp      | 21.43 %         | 0.006                |
| 3-5-7   | 977   | 49.44 % | 1.070 bp      | 18.83 %         | −0.002               |
| 5-7-10  | 399   | 68.67 % | 0.984 bp      | 29.57 %         | 0.014                |
| 7-10-30 | 8     | 75.00 % | 1.038 bp      | 0.00 %          | 3.896                |

**Qualitative finding:** Realized daily changes are rarely instrument-parallel
(median R+ ≈ 2 bp). Gross gains are modest. Non-level curve moves dominate
realized outcomes.

**Plots:** `exp4_pnl_hist.png`, `exp4_rplus_scatter.png`

---

## Exp 5 — Transaction-Cost-Adjusted Realized P&L

**Objective:** Apply the paper's benchmark 0.125 bp half-spread transaction
cost at entry and exit, and measure how costs reduce gross profitability.

**Cost assumption:** Half-spread = 0.125 bp, applied to each leg weighted by
its annuity, at both entry and exit.

### Overall Statistics

| Metric                        | Realised          | Paper Target      |
|-------------------------------|-------------------|-------------------|
| Gross P&L positive            | **52.43 %**       | 52.434 %          |
| Positive after entry cost     | **40.37 %**       | 40.373 %          |
| Positive after round-trip cost| **31.88 %**       | 31.887 %          |
| Mean gross P&L                | **0.137 bp**      | 0.137 bp          |
| Median gross P&L              | **0.015 bp**      | 0.015 bp          |
| Mean round-trip net P&L       | **−1.593 bp**     | −1.593 bp         |
| Median round-trip net P&L     | **−1.538 bp**     | −1.538 bp         |
| Mean TC (entry)               | **0.865 bp**      | —                 |
| Mean TC (exit)                | **0.865 bp**      | —                 |

### Representative-Triplet Cost-Adjusted Results

| Triplet | N     | Gross+ % | Entry-Net+ % | Round-Trip+ % | Mean RT Net P&L (bp) |
|---------|-------|---------|-------------|--------------|----------------------|
| 1-2-3   | 2,459 | 55.35 % | 42.54 %     | 31.84 %      | −0.899               |
| 2-3-4   | 1,764 | 57.94 % | 41.67 %     | 23.53 %      | −1.292               |
| 3-4-5   | 1,456 | 55.43 % | 40.80 %     | 23.42 %      | −1.553               |
| 3-5-7   | 977   | 49.44 % | 42.17 %     | 25.90 %      | −1.886               |
| 5-7-10  | 399   | 68.67 % | 43.86 %     | 29.57 %      | −1.832               |
| 7-10-30 | 8     | 75.00 % | 75.00 %     | 50.00 %      | +0.376               |

**Qualitative finding:** Transaction costs substantially reduce or largely
eliminate the gross advantage of annuity-convex butterflies. The gross positive
frequency of ~52% falls to ~32% after a single round-trip, confirming the
paper's conclusion that convexity alone is insufficient to generate consistent
post-cost profits at daily frequency.

**Plot:** `exp5_cost_comparison.png`

---

## Summary

All five experiments produce results consistent with the paper's theoretical
predictions and reported empirical targets:

1. **Exp 1 & 2 (Theoretical):** Non-negativity of butterfly revaluation under
   instrument-based parallel shifts is confirmed analytically and numerically.
   Annuity-coordinate convexity (not maturity) is the correct classification.

2. **Exp 3 (Curve Construction):** The FRED LIBOR panel reproduces all target
   statistics exactly (4,078 dates, 24.03% annuity-convex frequency, −18.80 bp
   mean spread). Convexity is front-end concentrated.

3. **Exp 4 (Gross P&L):** Realized next-observation P&L confirms that markets
   deviate from idealized parallelity (median R+ ≈ 2 bp) and that gross gains
   are small and only slightly above 50%.

4. **Exp 5 (Cost-Adjusted):** A round-trip cost of ~1.73 bp (entry + exit)
   reduces the positive-P&L frequency from 52% to 32%, confirming the paper's
   negative conclusion on practical profitability.
