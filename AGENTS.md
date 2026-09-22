# Repository Knowledge — Fixed-Income Butterfly Pricing

## Project Layout

```
src/
  __init__.py
  theoretical/
    __init__.py
    zero_coupon_butterfly.py   # exp_1: zero-coupon fly, instrument-based parallel shifts
    par_swap_butterfly.py      # exp_2: par-swap fly in annuity coordinates
  empirical/
    __init__.py
    curve_builder.py           # FRED download, semiannual par grid, bootstrap, loglinear_df
    triplet_classifier.py      # 56-triplet B/B̃ classification, regime labels, shape stats
    pnl_calculator.py          # next-observation P&L for annuity-convex triplets
    cost_adjuster.py           # transaction cost application (HALF_SPREAD=0.125 bp)
exp/
  exp1_zero_coupon.py          # validation + plots for exp_1
  exp2_par_swap.py             # validation + plots for exp_2
  exp3_curve_construction.py   # downloads FRED, builds curves, classifies 56 triplets
  exp4_realized_pnl.py         # next-obs P&L, parallelity range, rep-triplet table
  exp5_cost_adjusted.py        # TC-adjusted P&L, gross/entry-net/round-trip comparison
results/                       # auto-created by experiment scripts
data/                          # parquet cache: curves_daily, triplets_shape, pnl_next_obs
tests/                         # unit tests
```

## Conventions

* **All rates are in decimal form** (5 % → 0.05).
* Maturities / tenors are in years.
* Par curves are **annual-pay** (one coupon per year).
* numpy is the only numeric dependency inside `src/`; experiment scripts additionally use pandas and matplotlib.

## Key Mathematical Relationships

### exp_1 — Zero-coupon butterfly weights
Given T1 < T2 < T3:
- λ1 = T3 − T2, λ2 = T3 − T1, λ3 = T2 − T1
- `V_shift(a) = λ1·exp(−a·T1) + λ3·exp(−a·T3) − λ2·exp(−a·T2)`
- V_shift(0) = 0 exactly; V_shift(a) ≥ 0 for all a (Jensen/convexity).
- `V(a,h) = λ1·exp(h·y1−a(T1−h)) + λ3·exp(h·y3−a(T3−h)) − λ2·exp(h·y2−a(T2−h))`
- Maturity-coord convexity condition: (T3−T2)·y1 + (T2−T1)·y3 ≥ (T3−T1)·y2

### exp_2 — Par-swap butterfly weights (annuity coordinates)
Bootstrap recursion: `p_n = (1 − x_n·P_{n−1}) / (1 + x_n)`, P_0 = 0
Shifted annuity: `P_n(y) = (1 + P_{n−1}(y)) / (1 + x_n + y)`, P_0(y) = 0

At y = 0, `P_n(y) == P_n` (bootstrapped annuity) — verified numerically to < 1e-10.

Annuity weights (given unshifted P_{n1}, P_{n2}, P_{n3}):
- λ1 = P3 − P2, λ2 = P3 − P1, λ3 = P2 − P1
- `V_shift(y) = −y · [λ1·P_{n1}(y) + λ3·P_{n3}(y) − λ2·P_{n2}(y)]`
- V_shift(0) = 0 exactly (trivially via −0·[...]).
- V_shift(y) ≥ 0 for all valid y (convexity in annuity space).

Maturity weights: `wt1=(T3−T2)/(T3−T1)`, `wt3=(T2−T1)/(T3−T1)`, `wt2=1.0`.
wt1 + wt3 = 1 by construction.

## Running the Experiments

```bash
cd /workspace/project
python exp/exp1_zero_coupon.py   # → results/exp1_summary.csv + 2 PNGs
python exp/exp2_par_swap.py      # → results/exp2_summary.csv + 1 PNG
```

Both scripts insert the project root into `sys.path` automatically.

Exp3-5 scripts also insert `src/` into `sys.path` and cache results in `data/` as parquet for fast reloads:
- `python exp/exp3_curve_construction.py` � FRED download, curve bootstrap, shape classification (needs FRED access)
- `python exp/exp4_realized_pnl.py` � next-obs P&L (loads parquet if present)
- `python exp/exp5_cost_adjusted.py` � TC-adjusted P&L (loads parquet if present)

## Empirical Module Design Notes

### curve_builder
- FRED DSWP series arrive in percent; divide by 100 to get decimal.
- Semiannual grid: 60 nodes 0.5, 1.0, �, 30.0 Y.  Maturity T years -> index 2*T-1 (0-based).
- 0.5 Y node = 1 Y quoted rate (no 6 M FRED quote).
- Bootstrap: D_n = (1 - S_n*alpha*cumsum_D_prev) / (1 + S_n*alpha), alpha=0.5.
- loglinear_df returns 1.0 for tau <= first node (D(0) ~ 1 approximation).

### triplet_classifier
- 56 C(8,3) triplets from [1,2,3,4,5,7,10,30].
- Annuity weights w1+w3=1 exactly; annuity_convex = (B > 0).
- Regimes: pre_crisis (<2008), crisis (2008-2009), post_crisis (>=2010).

### pnl_calculator
- own_instrument_annuity: sums alpha*D_+(j*alpha-h) for j*alpha > h.
- own_instrument_float_leg: F = D_+(delta_f-h)/D_t(delta_f) - D_+(Ti-h).
- parallelity_range input/output both in bp.
- gross_pnl_bp = (w1*V1 - V2 + w3*V3) * 10000.

### cost_adjuster
- HALF_SPREAD = 0.125 bp; TC in bp-year units consistent with gross_pnl_bp.
- round_trip_net_pnl = gross_pnl_bp - TC_entry - TC_exit.



## Important Notes

* The `results/` directory is created by the scripts if absent.
* `V_shift_min` in exp1 is always ≈ 0 (minimum of a non-negative function achieved at a = 0).
* `V_hold_min_at_small_h` can be slightly negative for upward-sloping curves at long maturities — the carry does not fully offset the curve's steepness at h = 0.01.
* In exp2, the inverted curve in `CURVES` is a perfect arithmetic series in maturity, so `mat_spread` is always 0 for those rows (linear interpolation is exact).
