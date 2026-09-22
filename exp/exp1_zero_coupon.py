"""
exp_1: Zero-coupon butterfly under instrument-based parallel shifts.

Validates the theoretical properties of the zero-coupon butterfly:
  * V_shift(0) = 0  (no PnL at zero shift — exact identity)
  * V_shift(a) >= 0 for all a  (long-convexity property via Jensen)
  * V(a, h) >= 0 for short holding horizons
  * maturity convexity indicator sign behaviour across yield shapes

Outputs are saved to results/:
  results/exp1_summary.csv
  results/exp1_shift_value.png
  results/exp1_holding_value_heatmap.png
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── path setup ─────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.theoretical.zero_coupon_butterfly import (
    build_zero_butterfly_weights,
    discount_factors,
    maturity_convexity_indicator,
    zero_holding_value,
    zero_shift_value,
)

# ── output directory ────────────────────────────────────────────────────────────
RESULTS_DIR = os.path.join(_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── experiment parameters ───────────────────────────────────────────────────────
MATURITY_TRIPLES = [
    (1, 2, 3),
    (2, 5, 10),
    (5, 10, 30),
]

YIELD_SCENARIOS = {
    "upward":   lambda T1, T2, T3: np.array([0.02, 0.03, 0.04]),
    "flat":     lambda T1, T2, T3: np.array([0.03, 0.03, 0.03]),
    "inverted": lambda T1, T2, T3: np.array([0.04, 0.03, 0.02]),
}

A_GRID_FINE = np.linspace(-0.02, 0.02, 201)   # for V_shift verification
A_GRID_COARSE = np.linspace(-0.02, 0.02, 41)  # for V(a,h) heatmap


# ── helper ──────────────────────────────────────────────────────────────────────
def _h_grid(T1: float, n_points: int = 20) -> np.ndarray:
    """Return a holding-period grid from 0.01 to 0.9*T1."""
    return np.linspace(0.01, 0.9 * T1, n_points)


# ── main loop ───────────────────────────────────────────────────────────────────
records = []

for T1, T2, T3 in MATURITY_TRIPLES:
    T = np.array([T1, T2, T3], dtype=float)
    for scenario_name, y_fn in YIELD_SCENARIOS.items():
        y = y_fn(T1, T2, T3)
        label = f"({T1},{T2},{T3}) {scenario_name}"

        # (a) V_shift(0) must equal zero
        v0 = zero_shift_value(T, y, 0.0)
        assert abs(v0) < 1e-12, (
            f"{label}: V_shift(0) = {v0:.3e}, expected 0 (< 1e-12)"
        )

        # (b) V_shift(a) >= 0 over fine grid
        v_shift_grid = np.array([zero_shift_value(T, y, a) for a in A_GRID_FINE])
        assert np.all(v_shift_grid >= -1e-12), (
            f"{label}: V_shift has negative values: min = {v_shift_grid.min():.3e}"
        )
        v_shift_min = float(v_shift_grid.min())

        # (c) V(a, h) over 2-D grid — record minimum at smallest h (h = 0.01)
        h_grid = _h_grid(T1)
        h_small = h_grid[0]  # = 0.01
        v_hold_small_h = np.array(
            [zero_holding_value(T, y, a, h_small) for a in A_GRID_COARSE]
        )
        v_hold_min = float(v_hold_small_h.min())

        # (d) Maturity convexity indicator
        convex = maturity_convexity_indicator(T, y)

        # Discount factors (informational)
        pi = discount_factors(T, y)

        records.append(
            dict(
                T1=T1, T2=T2, T3=T3,
                y1=round(y[0], 4),
                y2=round(y[1], 4),
                y3=round(y[2], 4),
                scenario=scenario_name,
                convex=convex,
                V_shift_min=round(v_shift_min, 6),
                V_hold_min_at_small_h=round(v_hold_min, 6),
            )
        )
        print(
            f"[OK] {label:30s}  convex={str(convex):5s}  "
            f"V_shift_min={v_shift_min:+.4e}  V_hold_min={v_hold_min:+.4e}"
        )

# ── build and print summary DataFrame ──────────────────────────────────────────
summary = pd.DataFrame(
    records,
    columns=["T1", "T2", "T3", "y1", "y2", "y3", "convex",
             "V_shift_min", "V_hold_min_at_small_h"],
)
print("\n=== EXP1 SUMMARY ===")
print(summary.to_string(index=False))

# Save CSV
csv_path = os.path.join(RESULTS_DIR, "exp1_summary.csv")
summary.to_csv(csv_path, index=False)
print(f"\nSaved: {csv_path}")

# ── plot 1: V_shift(a) — upward-sloping scenarios for all maturity triples ─────
fig1, ax1 = plt.subplots(figsize=(9, 5))
colors = ["steelblue", "darkorange", "seagreen"]
for (T1, T2, T3), color in zip(MATURITY_TRIPLES, colors):
    T = np.array([T1, T2, T3], dtype=float)
    y = YIELD_SCENARIOS["upward"](T1, T2, T3)
    v_vals = np.array([zero_shift_value(T, y, a) for a in A_GRID_FINE])
    ax1.plot(
        A_GRID_FINE, v_vals,
        color=color,
        label=f"T=({T1},{T2},{T3}), y=(0.02,0.03,0.04)",
    )

ax1.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax1.axvline(0, color="black", linewidth=0.8, linestyle="--")
ax1.set_xlabel("Parallel shift  $a$")
ax1.set_ylabel("$V_{\\mathrm{shift}}(a)$")
ax1.set_title("Zero-coupon butterfly shift value — upward-sloping yields")
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)
fig1.tight_layout()

png1 = os.path.join(RESULTS_DIR, "exp1_shift_value.png")
fig1.savefig(png1, dpi=150)
plt.close(fig1)
print(f"Saved: {png1}")

# ── plot 2: V(a, h) heatmap — (2, 5, 10) upward-sloping ─────────────────────
T_rep = np.array([2.0, 5.0, 10.0])
y_rep = np.array([0.02, 0.03, 0.04])
h_grid_rep = _h_grid(T_rep[0], n_points=40)

# Build 2-D array:  rows = h values, columns = a values
Z = np.zeros((len(h_grid_rep), len(A_GRID_COARSE)))
for i, h in enumerate(h_grid_rep):
    for j, a in enumerate(A_GRID_COARSE):
        Z[i, j] = zero_holding_value(T_rep, y_rep, a, h)

fig2, ax2 = plt.subplots(figsize=(9, 5))
c = ax2.pcolormesh(
    A_GRID_COARSE, h_grid_rep, Z,
    cmap="RdYlGn", shading="auto",
)
fig2.colorbar(c, ax=ax2, label="$V(a, h)$")
ax2.set_xlabel("Parallel shift  $a$")
ax2.set_ylabel("Holding period  $h$  (years)")
ax2.set_title(
    "Holding-value heatmap: zero-coupon butterfly  $(T_1,T_2,T_3)=(2,5,10)$,  "
    "$y=(0.02,0.03,0.04)$"
)
ax2.axvline(0, color="white", linewidth=0.8, linestyle="--")
fig2.tight_layout()

png2 = os.path.join(RESULTS_DIR, "exp1_holding_value_heatmap.png")
fig2.savefig(png2, dpi=150)
plt.close(fig2)
print(f"Saved: {png2}")

print("\nEXP1 COMPLETE")
