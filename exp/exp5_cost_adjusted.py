"""Experiment 5 – Transaction-cost-adjusted butterfly P&L.

Loads (or rebuilds) the next-observation P&L dataset, applies a benchmark
0.125 bp half bid-ask spread to each entry and exit, and reports net P&L
statistics together with a representative-triplet comparison chart.

Expected outputs
----------------
results/exp5_cost_stats.csv
results/exp5_rep_triplets_cost.csv
results/exp5_cost_comparison.png
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from empirical.curve_builder import build_complete_curve_panel, build_curve_for_date
from empirical.triplet_classifier import build_triplet_panel
from empirical.pnl_calculator import compute_next_obs_pnl
from empirical.cost_adjuster import (
    HALF_SPREAD,
    compute_cost_adjusted_pnl,
    summarize_cost_adjusted_results,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = os.path.join(os.path.dirname(__file__), '..')
DATA_DIR = os.path.join(ROOT, 'data')
RESULTS_DIR = os.path.join(ROOT, 'results')
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

CURVES_PARQUET = os.path.join(DATA_DIR, 'curves_daily.parquet')
TRIPLETS_PARQUET = os.path.join(DATA_DIR, 'triplets_shape.parquet')
PNL_PARQUET = os.path.join(DATA_DIR, 'pnl_next_obs.parquet')
COST_PNL_PARQUET = os.path.join(DATA_DIR, 'pnl_cost_adjusted.parquet')

REPRESENTATIVE_TRIPLETS = [
    (1, 2, 3), (2, 3, 4), (3, 4, 5), (3, 5, 7), (5, 7, 10), (7, 10, 30)
]

# ---------------------------------------------------------------------------
# Step 1 – Load or rebuild the P&L dataset
# ---------------------------------------------------------------------------
if os.path.exists(PNL_PARQUET):
    print('Loading P&L from parquet …')
    pnl_df = pd.read_parquet(PNL_PARQUET)

    # Also need curves dict for cost computation.
    if os.path.exists(CURVES_PARQUET):
        raw_rates = pd.read_parquet(CURVES_PARQUET)
        print('Re-bootstrapping curves …')
        curves = {date: build_curve_for_date(row) for date, row in raw_rates.iterrows()}
    else:
        print('Rebuilding curves (no parquet found) …')
        raw_rates, curves = build_complete_curve_panel()
else:
    print('Building full pipeline from scratch …')
    if os.path.exists(CURVES_PARQUET):
        raw_rates = pd.read_parquet(CURVES_PARQUET)
        curves = {date: build_curve_for_date(row) for date, row in raw_rates.iterrows()}
        if os.path.exists(TRIPLETS_PARQUET):
            triplet_panel = pd.read_parquet(TRIPLETS_PARQUET)
        else:
            triplet_panel = build_triplet_panel(raw_rates, curves)
            triplet_panel.to_parquet(TRIPLETS_PARQUET, index=False)
    else:
        raw_rates, curves = build_complete_curve_panel()
        raw_rates.to_parquet(CURVES_PARQUET)
        triplet_panel = build_triplet_panel(raw_rates, curves)
        triplet_panel.to_parquet(TRIPLETS_PARQUET, index=False)

    pnl_df = compute_next_obs_pnl(triplet_panel, raw_rates, curves)
    pnl_df.to_parquet(PNL_PARQUET, index=False)

print(f'  Observations: {len(pnl_df)}')

# ---------------------------------------------------------------------------
# Step 2 – Apply transaction costs
# ---------------------------------------------------------------------------
if os.path.exists(COST_PNL_PARQUET):
    print('Loading cost-adjusted P&L from parquet …')
    ca_df = pd.read_parquet(COST_PNL_PARQUET)
else:
    print(f'Applying transaction costs (half spread = {HALF_SPREAD} bp) …')
    ca_df = compute_cost_adjusted_pnl(pnl_df, curves)
    ca_df.to_parquet(COST_PNL_PARQUET, index=False)
    print(f'  Saved → {COST_PNL_PARQUET}')

# ---------------------------------------------------------------------------
# Step 3 – Overall statistics
# ---------------------------------------------------------------------------
print('\n--- Overall cost-adjusted P&L statistics ---')
summary = summarize_cost_adjusted_results(ca_df)
print(summary.T.to_string(header=False))

print(
    f'\n  Positive-P&L fractions:'
    f'\n    Gross         : {ca_df["gross_pos"].mean():.3%}'
    f'\n    Entry-net     : {ca_df["entry_net_pos"].mean():.3%}'
    f'\n    Round-trip-net: {ca_df["round_trip_net_pos"].mean():.3%}'
)
print(
    f'\n  Mean gross P&L     : {ca_df["gross_pnl_bp"].mean():.4f} bp'
    f'\n  Median gross P&L   : {ca_df["gross_pnl_bp"].median():.4f} bp'
    f'\n  Mean round-trip    : {ca_df["round_trip_net_pnl"].mean():.4f} bp'
    f'\n  Median round-trip  : {ca_df["round_trip_net_pnl"].median():.4f} bp'
)

summary.to_csv(os.path.join(RESULTS_DIR, 'exp5_cost_stats.csv'), index=False)
print('\n  Saved → results/exp5_cost_stats.csv')

# ---------------------------------------------------------------------------
# Step 4 – Representative triplet cost table
# ---------------------------------------------------------------------------
print('\n--- Representative triplets (cost-adjusted) ---')
rep_rows = []
for T1, T2, T3 in REPRESENTATIVE_TRIPLETS:
    sub = ca_df[(ca_df['T1'] == T1) & (ca_df['T2'] == T2) & (ca_df['T3'] == T3)]
    if sub.empty:
        continue
    rep_rows.append({
        'triplet': f'{T1}-{T2}-{T3}',
        'n_obs': len(sub),
        'gross_pos_rate': sub['gross_pos'].mean(),
        'entry_net_pos_rate': sub['entry_net_pos'].mean(),
        'round_trip_pos_rate': sub['round_trip_net_pos'].mean(),
        'mean_gross_pnl_bp': sub['gross_pnl_bp'].mean(),
        'mean_entry_net_pnl_bp': sub['entry_net_pnl'].mean(),
        'mean_round_trip_pnl_bp': sub['round_trip_net_pnl'].mean(),
        'mean_TC_entry_bp': sub['TC_entry'].mean(),
        'mean_TC_exit_bp': sub['TC_exit'].mean(),
    })

rep_df = pd.DataFrame(rep_rows)
print(rep_df.to_string(index=False))
rep_df.to_csv(os.path.join(RESULTS_DIR, 'exp5_rep_triplets_cost.csv'), index=False)
print('  Saved → results/exp5_rep_triplets_cost.csv')

# ---------------------------------------------------------------------------
# Plot – Bar chart: gross vs entry-net vs round-trip positive-P&L frequencies
# ---------------------------------------------------------------------------
labels = rep_df['triplet'].tolist()
x = np.arange(len(labels))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 5))
bars_gross = ax.bar(x - width, rep_df['gross_pos_rate'], width,
                    label='Gross', color='steelblue')
bars_entry = ax.bar(x,          rep_df['entry_net_pos_rate'], width,
                    label='Entry-net', color='darkorange')
bars_rt    = ax.bar(x + width,  rep_df['round_trip_pos_rate'], width,
                    label='Round-trip-net', color='seagreen')

ax.axhline(0.5, color='red', linestyle='--', linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=30, ha='right')
ax.set_ylabel('Fraction of observations with P&L > 0')
ax.set_title(
    f'P&L Sign Frequency: Gross vs Net (half spread = {HALF_SPREAD} bp)\n'
    'Representative Triplets'
)
ax.legend()
ax.set_ylim(0, 1)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, 'exp5_cost_comparison.png'), dpi=150)
plt.close(fig)
print('  Saved → results/exp5_cost_comparison.png')

print('\nEXP5 COMPLETE')
