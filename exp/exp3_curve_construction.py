"""Experiment 3 – Curve construction and butterfly shape classification.

Downloads USD LIBOR swap rates from FRED, builds the complete daily curve
panel, classifies all 56 three-maturity butterfly triplets, and saves the
results together with diagnostic plots.

Expected outputs
----------------
data/curves_daily.parquet      – daily par rates (decimal)
data/triplets_shape.parquet    – full (date × triplet) classification panel
results/exp3_shape_stats.csv   – shape frequency statistics
results/exp3_convexity_freq.png
results/exp3_regime_comparison.png
"""

import os
import sys

# Make the src package importable when the script is run directly.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from empirical.curve_builder import build_complete_curve_panel
from empirical.triplet_classifier import (
    ALL_TRIPLETS,
    build_triplet_panel,
    compute_shape_statistics,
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

# ---------------------------------------------------------------------------
# Step 1 – Download and build the complete curve panel
# ---------------------------------------------------------------------------
print('Building complete curve panel …')
raw_rates, curves = build_complete_curve_panel()

n_complete = len(raw_rates)
print(f'  Complete dates: {n_complete}  (expected ≈ 4 078)')

raw_rates.to_parquet(CURVES_PARQUET)
print(f'  Saved → {CURVES_PARQUET}')

# ---------------------------------------------------------------------------
# Step 2 – Classify all 56 triplets for every date
# ---------------------------------------------------------------------------
print('Classifying all 56 triplets …')
triplet_panel = build_triplet_panel(raw_rates, curves)

n_rows = len(triplet_panel)
print(f'  Panel rows: {n_rows}  ({n_complete} dates × 56 triplets = {n_complete * 56})')

triplet_panel.to_parquet(TRIPLETS_PARQUET, index=False)
print(f'  Saved → {TRIPLETS_PARQUET}')

# ---------------------------------------------------------------------------
# Step 3 – Shape statistics
# ---------------------------------------------------------------------------
print('\nComputing shape statistics …')
stats = compute_shape_statistics(triplet_panel)

overall = stats['overall']
by_regime = stats['by_regime']

print('\n--- Overall annuity-convex frequency (top 10 triplets) ---')
top10 = overall['annuity_convex_freq'].sort_values(ascending=False).head(10)
print(top10.to_string())

print('\n--- Regime breakdown (annuity_convex_freq) ---')
regime_pivot = by_regime['annuity_convex_freq'].unstack('regime')
print(regime_pivot.to_string())

# Save to CSV
overall_out = overall.reset_index()
overall_out.to_csv(os.path.join(RESULTS_DIR, 'exp3_shape_stats.csv'), index=False)
by_regime_out = by_regime.reset_index()
by_regime_out.to_csv(
    os.path.join(RESULTS_DIR, 'exp3_shape_stats_by_regime.csv'), index=False
)
print(f'\n  Saved → results/exp3_shape_stats.csv')

# ---------------------------------------------------------------------------
# Plot 1 – Frequency of B > 0 per triplet
# ---------------------------------------------------------------------------
freq = overall['annuity_convex_freq'].values
triplet_labels = [f'{t[0]}-{t[1]}-{t[2]}' for t in ALL_TRIPLETS]

fig, ax = plt.subplots(figsize=(18, 5))
x_pos = np.arange(len(freq))
ax.bar(x_pos, freq, color='steelblue', edgecolor='white', linewidth=0.4)
ax.axhline(0.5, color='red', linestyle='--', linewidth=0.8, label='50%')
ax.set_xticks(x_pos)
ax.set_xticklabels(triplet_labels, rotation=90, fontsize=6)
ax.set_ylabel('Fraction of dates with B > 0 (annuity-convex)')
ax.set_title('Annuity-Convex Butterfly Frequency by Triplet (2000–2016)')
ax.legend()
ax.set_ylim(0, 1)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, 'exp3_convexity_freq.png'), dpi=150)
plt.close(fig)
print('  Saved → results/exp3_convexity_freq.png')

# ---------------------------------------------------------------------------
# Plot 2 – Regime comparison
# ---------------------------------------------------------------------------
regimes = ['pre_crisis', 'crisis', 'post_crisis']
regime_colors = {'pre_crisis': 'steelblue', 'crisis': 'firebrick', 'post_crisis': 'seagreen'}

# Only include triplets present in by_regime
try:
    regime_pivot_plot = by_regime['annuity_convex_freq'].unstack('regime')
except Exception:
    regime_pivot_plot = by_regime[['annuity_convex_freq', 'regime']].reset_index().pivot(
        index=['T1', 'T2', 'T3'], columns='regime', values='annuity_convex_freq'
    )

fig, axes = plt.subplots(3, 1, figsize=(18, 12), sharex=True, sharey=True)
for ax, regime in zip(axes, regimes):
    if regime in regime_pivot_plot.columns:
        vals = regime_pivot_plot[regime].values
    else:
        vals = np.full(len(ALL_TRIPLETS), np.nan)
    ax.bar(x_pos, vals, color=regime_colors[regime], edgecolor='white', linewidth=0.3)
    ax.axhline(0.5, color='black', linestyle='--', linewidth=0.7)
    ax.set_title(regime.replace('_', ' ').title())
    ax.set_ylabel('Freq. B > 0')
    ax.set_ylim(0, 1)

axes[-1].set_xticks(x_pos)
axes[-1].set_xticklabels(triplet_labels, rotation=90, fontsize=6)
fig.suptitle('Annuity-Convex Frequency by Regime', fontsize=13)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, 'exp3_regime_comparison.png'), dpi=150)
plt.close(fig)
print('  Saved → results/exp3_regime_comparison.png')

print('\nEXP3 COMPLETE')
