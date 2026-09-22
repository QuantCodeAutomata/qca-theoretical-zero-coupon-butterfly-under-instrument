# Fixed-Income Butterfly Pricing — Theoretical and Empirical Replication

This repository replicates the theoretical and empirical analyses from the
paper on zero-coupon and par-swap butterfly strategies under instrument-based
parallel shifts.

## Project Structure

```
src/
  theoretical/
    zero_coupon_butterfly.py   # Exp 1 — zero-coupon butterfly formulas
    par_swap_butterfly.py      # Exp 2 — par-swap butterfly in annuity coords
  empirical/
    curve_builder.py           # FRED download, semiannual grid, bootstrap
    triplet_classifier.py      # 56-triplet B/B̃ classification, regime labels
    pnl_calculator.py          # next-observation P&L for annuity-convex triplets
    cost_adjuster.py           # transaction cost application (HALF_SPREAD=0.125 bp)
exp/
  exp1_zero_coupon.py          # validation + plots
  exp2_par_swap.py             # validation + plots
  exp3_curve_construction.py   # FRED curve build, shape classification
  exp4_realized_pnl.py         # next-obs P&L, parallelity range
  exp5_cost_adjusted.py        # TC-adjusted P&L
data/                          # parquet cache (auto-generated)
results/
  RESULTS.md                   # metrics summary
  *.png                        # plots
  *.csv                        # tabular results
tests/                         # pytest unit tests
```

## Experiments

| ID    | Title                                              |
|-------|----------------------------------------------------|
| Exp 1 | Zero-coupon butterfly under instrument-based shifts|
| Exp 2 | Par-swap butterfly in annuity coordinates          |
| Exp 3 | USD LIBOR curve construction and convexity classes |
| Exp 4 | Next-observation realized P&L and parallelity      |
| Exp 5 | Transaction-cost-adjusted realized P&L             |

## Requirements

All dependencies are listed in `requirements.txt`. Install with:

```bash
pip install -r requirements.txt
```

The empirical experiments (Exp 3–5) require a FRED API key set as:

```bash
export FRED_API_KEY=<your_key>
```

## Running the Experiments

```bash
# Theoretical
python exp/exp1_zero_coupon.py
python exp/exp2_par_swap.py

# Empirical (requires FRED access; Exp 4 and 5 load parquet cache if present)
python exp/exp3_curve_construction.py
python exp/exp4_realized_pnl.py
python exp/exp5_cost_adjusted.py
```

## Running Tests

```bash
pytest tests/ -v
```

All 113 unit tests should pass.

## Key Results

See [results/RESULTS.md](results/RESULTS.md) for full metrics.

- **Theoretical:** V_shift(a) ≥ 0 for both signs of common shift; maturity-convex
  yield triples produce positive short-horizon carry. Annuity coordinates (not
  calendar maturity) are the correct measure of par-swap butterfly convexity.

- **Empirical (Exp 3):** 4,078 complete-curve dates; 24.03% annuity-convex
  frequency; front-end of the curve dominates convexity occurrence.

- **Empirical (Exp 4):** Median departure-from-parallelity R+ ≈ 2 bp; gross
  positive P&L frequency ≈ 52%.

- **Empirical (Exp 5):** After a round-trip cost of ~1.73 bp, positive-P&L
  frequency falls from 52% to 32%, confirming practical profitability is
  largely eliminated by transaction costs.

## Data Source

Empirical data: FRED USD LIBOR swap series DSWP1, DSWP2, DSWP3, DSWP4,
DSWP5, DSWP7, DSWP10, DSWP30 (2000-07-03 through 2016-10-28).
