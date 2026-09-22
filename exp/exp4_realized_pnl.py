"""Experiment 4 – Next-observation realized P&L for annuity-convex butterflies.

Loads (or rebuilds) the complete curve panel, computes the next-observation
mark-to-market P&L for every annuity-convex (date, triplet) pair, and saves
aggregate statistics together with diagnostic plots.

Expected outputs
----------------
results/exp4_pnl_stats.csv
results/exp4_rep_triplets.csv
results/exp4_pnl_hist.png
results/exp4_rplus_scatter.png
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from empirical.curve_builder import build_complete_curve_panel
from empirical.triplet_classifier import build_triplet_panel
from empirical.pnl_calculator import compute_next_obs_pnl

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

REPRESENTATIVE_TRIPLETS = [
    (1, 2, 3), (2, 3, 4), (3, 4, 5), (3, 5, 7), (5, 7, 10), (7, 10, 30)
]

# ---------------------------------------------------------------------------
# Step 1 – Load or rebuild the curve panel
# ---------------------------------------------------------------------------
if os.path.exists(CURVES_PARQUET) and os.path.exists(TRIPLETS_PARQUET):
    print('Loading curve panel from parquet …')
    raw_rates = pd.read_parquet(CURVES_PARQUET)
    triplet_panel = pd.read_parquet(TRIPLETS_PARQUET)
    # Re-build the curves dict (discount factors are not stored in parquet).
    print('Re-bootstrapping curves …')
    from empirical.curve_builder import build_curve_for_date
    curves = {date: build_curve_for_date(row) for date, row in raw_rates.iterrows()}
else:
    print('Building complete curve panel …')
    raw_rates, curves = build_complete_curve_panel()
    raw_rates.to_parquet(CURVES_PARQUET)
    triplet_panel = build_triplet_panel(raw_rates, curves)
    triplet_panel.to_parquet(TRIPLETS_PARQUET, index=False)
    print(f'  Saved panels → {DATA_DIR}')

print(f'  Dates: {len(raw_rates)}  |  Triplet-panel rows: {len(triplet_panel)}')

# ---------------------------------------------------------------------------
# Step 2 – Compute next-observation P&L
# ---------------------------------------------------------------------------
if os.path.exists(PNL_PARQUET):
    print('Loading P&L from parquet …')
    pnl_df = pd.read_parquet(PNL_PARQUET)
else:
    print('Computing next-observation P&L …')
    pnl_df = compute_next_obs_pnl(triplet_panel, raw_rates, curves)
    pnl_df.to_parquet(PNL_PARQUET, index=False)
    print(f'  Saved → {PNL_PARQUET}')

n_obs = len(pnl_df)
print(f'  Annuity-convex observations with successor: {n_obs}  (expected ≈ 54 878)')

# ---------------------------------------------------------------------------
# Step 3 – Overall statistics
# ---------------------------------------------------------------------------
print('\n--- Overall P&L statistics ---')

median_R = pnl_df['R_plus_bp'].median()
p90_R = pnl_df['R_plus_bp'].quantile(0.90)
frac_010 = pnl_df['within_010bp'].mean()
frac_025 = pnl_df['within_025bp'].mean()
frac_050 = pnl_df['within_050bp'].mean()
frac_pos = (pnl_df['gross_pnl_bp'] > 0).mean()
mean_pnl = pnl_df['gross_pnl_bp'].mean()
med_pnl = pnl_df['gross_pnl_bp'].median()

print(f'  Median R+          : {median_R:.4f} bp')
print(f'  90th pct R+        : {p90_R:.4f} bp')
print(f'  Within 0.10 bp     : {frac_010:.3%}')
print(f'  Within 0.25 bp     : {frac_025:.3%}')
print(f'  Within 0.50 bp     : {frac_050:.3%}')
print(f'  Gross P&L > 0      : {frac_pos:.3%}')
print(f'  Mean gross P&L     : {mean_pnl:.4f} bp')
print(f'  Median gross P&L   : {med_pnl:.4f} bp')

overall_stats = pd.DataFrame([{
    'n_obs': n_obs,
    'median_R_plus_bp': median_R,
    'p90_R_plus_bp': p90_R,
    'frac_within_010bp': frac_010,
    'frac_within_025bp': frac_025,
    'frac_within_050bp': frac_050,
    'gross_pos_rate': frac_pos,
    'mean_gross_pnl_bp': mean_pnl,
    'median_gross_pnl_bp': med_pnl,
}])
overall_stats.to_csv(os.path.join(RESULTS_DIR, 'exp4_pnl_stats.csv'), index=False)
print('  Saved → results/exp4_pnl_stats.csv')

# ---------------------------------------------------------------------------
# Step 4 – Representative triplet table
# ---------------------------------------------------------------------------
print('\n--- Representative triplets ---')
rep_rows = []
for T1, T2, T3 in REPRESENTATIVE_TRIPLETS:
    sub = pnl_df[(pnl_df['T1'] == T1) & (pnl_df['T2'] == T2) & (pnl_df['T3'] == T3)]
    if sub.empty:
        continue
    rep_rows.append({
        'triplet': f'{T1}-{T2}-{T3}',
        'n_obs': len(sub),
        'gross_pos_rate': (sub['gross_pnl_bp'] > 0).mean(),
        'mean_gross_pnl_bp': sub['gross_pnl_bp'].mean(),
        'median_gross_pnl_bp': sub['gross_pnl_bp'].median(),
        'median_R_plus_bp': sub['R_plus_bp'].median(),
        'frac_within_025bp': sub['within_025bp'].mean(),
    })

rep_df = pd.DataFrame(rep_rows)
print(rep_df.to_string(index=False))
rep_df.to_csv(os.path.join(RESULTS_DIR, 'exp4_rep_triplets.csv'), index=False)
print('  Saved → results/exp4_rep_triplets.csv')

# ---------------------------------------------------------------------------
# Plot 1 – Histogram of gross P&L
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5))
pnl_clip = pnl_df['gross_pnl_bp'].clip(-5, 5)
ax.hist(pnl_clip, bins=120, color='steelblue', edgecolor='white', linewidth=0.3)
ax.axvline(0, color='red', linestyle='--', linewidth=1)
ax.axvline(med_pnl, color='orange', linestyle='-', linewidth=1.2,
           label=f'Median = {med_pnl:.3f} bp')
ax.set_xlabel('Gross P&L (bp, clipped ±5 bp)')
ax.set_ylabel('Count')
ax.set_title('Distribution of Next-Observation Gross P&L\n(annuity-convex triplets)')
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, 'exp4_pnl_hist.png'), dpi=150)
plt.close(fig)
print('  Saved → results/exp4_pnl_hist.png')

# ---------------------------------------------------------------------------
# Plot 2 – Scatter: R+ vs gross P&L
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))
sample = pnl_df.sample(min(10_000, len(pnl_df)), random_state=42)
ax.scatter(
    sample['R_plus_bp'],
    sample['gross_pnl_bp'],
    s=3, alpha=0.3, color='steelblue',
)
ax.axhline(0, color='red', linestyle='--', linewidth=0.8)
ax.set_xlim(left=0)
ax.set_xlabel('Parallelity range R+ (bp)')
ax.set_ylabel('Gross P&L (bp)')
ax.set_title('R+ vs Gross P&L (random sample of 10 000 obs.)')
plt.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, 'exp4_rplus_scatter.png'), dpi=150)
plt.close(fig)
print('  Saved → results/exp4_rplus_scatter.png')

print('\nEXP4 COMPLETE')
