"""
exp_2: Par-swap butterfly in annuity coordinates.

Validates the theoretical properties of the par-swap butterfly:
  * V_shift(0) = 0  (exact identity)
  * V_shift(y) >= 0 for all valid y  (long-convexity in annuity space)
  * Compares annuity-coordinate and maturity-coordinate convexity measures,
    identifying any disagreements between them.

Outputs are saved to results/:
  results/exp2_summary.csv
  results/exp2_shift_value.png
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

from src.theoretical.par_swap_butterfly import (
    annuity_bfly_weights,
    annuity_convexity_measure,
    annuity_P,
    bootstrap_discount_from_par_annual,
    maturity_bfly_weights,
    shifted_annuity_P,
    swap_shift_value,
)

# ── output directory ────────────────────────────────────────────────────────────
RESULTS_DIR = os.path.join(_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── synthetic par-rate curves ──────────────────────────────────────────────────
CURVES = {
    "upward_steep": np.array([
        0.020, 0.025, 0.030, 0.035, 0.040, 0.042, 0.043, 0.044, 0.045, 0.046
    ]),
    "flat": np.array([
        0.030, 0.030, 0.030, 0.030, 0.030, 0.030, 0.030, 0.030, 0.030, 0.030
    ]),
    "inverted": np.array([
        0.046, 0.044, 0.042, 0.040, 0.038, 0.036, 0.034, 0.032, 0.030, 0.028
    ]),
}

# ── maturity triples (1-based tenor indices into the 10-year curve) ────────────
TRIPLES = [
    (1, 2, 3),
    (2, 5, 7),
    (3, 5, 10),
]

# ── shift grid ─────────────────────────────────────────────────────────────────
Y_GRID = np.linspace(-0.01, 0.01, 201)


def _valid_shifts(x_curve: np.ndarray, n3: int, y_grid: np.ndarray) -> np.ndarray:
    """Filter y_grid to values where all shifted discount factors stay positive.

    The shifted annuity bootstrap requires 1 + x_k + y > 0 for k = 1..n3.
    With x_curve values > 0 and y in [-0.01, 0.01] this is always satisfied,
    but we filter defensively so no denominator is <= 0.
    """
    min_x = float(x_curve[:n3].min())
    lower_bound = -(1.0 + min_x) + 1e-9
    return y_grid[y_grid > lower_bound]


# ── main loop ───────────────────────────────────────────────────────────────────
records = []

# Collect (label, y_grid, v_shift_grid) for the shift-value plot
plot_data: list[dict] = []

for curve_name, x_curve in CURVES.items():
    discounts, annuities = bootstrap_discount_from_par_annual(x_curve)

    for n1, n2, n3 in TRIPLES:
        label = f"curve={curve_name} ({n1},{n2},{n3})"

        # (a) Unshifted annuities and butterfly weights
        P1 = annuity_P(discounts, n1)
        P2 = annuity_P(discounts, n2)
        P3 = annuity_P(discounts, n3)
        lambda1, lambda2, lambda3 = annuity_bfly_weights(P1, P2, P3)

        # (c) Maturity-coordinate weights
        wt1, wt3, wt2 = maturity_bfly_weights(float(n1), float(n2), float(n3))

        # (d) Verify V_shift(0) = 0
        v0 = swap_shift_value(x_curve, n1, n2, n3, shift=0.0)
        assert abs(v0) < 1e-12, (
            f"{label}: V_shift(0) = {v0:.3e}, expected 0 (< 1e-12)"
        )

        # (e) Verify V_shift(y) >= 0 over valid shift grid
        valid_y = _valid_shifts(x_curve, n3, Y_GRID)
        v_shift_vals = np.array(
            [swap_shift_value(x_curve, n1, n2, n3, shift=y) for y in valid_y]
        )
        assert np.all(v_shift_vals >= -1e-12), (
            f"{label}: V_shift has negative values: min = {v_shift_vals.min():.3e}"
        )
        v_shift_min = float(v_shift_vals.min())

        # (f) Annuity convexity measure and maturity spread
        x1, x2, x3 = x_curve[n1 - 1], x_curve[n2 - 1], x_curve[n3 - 1]
        ann_conv = annuity_convexity_measure(lambda1, lambda2, lambda3, x1, x2, x3)
        mat_spread = wt1 * x1 + wt3 * x3 - x2

        # (g) Sign disagreement between annuity and maturity convexity measures
        def _sign(v: float) -> int:
            if abs(v) < 1e-15:
                return 0
            return 1 if v > 0 else -1

        sign_ann = _sign(ann_conv)
        sign_mat = _sign(mat_spread)
        sign_disagree = (sign_ann != 0 and sign_mat != 0 and sign_ann != sign_mat)

        records.append(
            dict(
                curve=curve_name,
                n1=n1, n2=n2, n3=n3,
                x1=round(x1, 4), x2=round(x2, 4), x3=round(x3, 4),
                lambda1=round(lambda1, 4),
                lambda2=round(lambda2, 4),
                lambda3=round(lambda3, 4),
                wt1=round(wt1, 4), wt3=round(wt3, 4),
                ann_convexity=round(ann_conv, 6),
                mat_spread=round(mat_spread, 6),
                sign_disagree=sign_disagree,
                V_shift_min=round(v_shift_min, 8),
            )
        )

        plot_data.append(
            dict(
                label=f"({n1},{n2},{n3}) {curve_name[:3]}",
                y_grid=valid_y,
                v_vals=v_shift_vals,
            )
        )

        print(
            f"[OK] {label:35s}  ann_conv={ann_conv:+.5f}  "
            f"mat_spread={mat_spread:+.5f}  disagree={sign_disagree}  "
            f"V_shift_min={v_shift_min:+.4e}"
        )

# ── summary DataFrame ───────────────────────────────────────────────────────────
summary = pd.DataFrame(
    records,
    columns=[
        "curve", "n1", "n2", "n3",
        "x1", "x2", "x3",
        "lambda1", "lambda2", "lambda3",
        "wt1", "wt3",
        "ann_convexity", "mat_spread",
        "sign_disagree", "V_shift_min",
    ],
)

print("\n=== EXP2 SUMMARY ===")
print(summary.to_string(index=False))

csv_path = os.path.join(RESULTS_DIR, "exp2_summary.csv")
summary.to_csv(csv_path, index=False)
print(f"\nSaved: {csv_path}")

# ── disagreement report ─────────────────────────────────────────────────────────
n_disagree = int(summary["sign_disagree"].sum())
print(
    f"\nSign disagreement between annuity-coord and maturity-coord convexity: "
    f"{n_disagree} / {len(summary)} scenarios"
)
if n_disagree > 0:
    print("Disagreeing rows:")
    print(
        summary[summary["sign_disagree"]][
            ["curve", "n1", "n2", "n3", "ann_convexity", "mat_spread"]
        ].to_string(index=False)
    )

# ── plot: V_shift(y) for multiple scenarios ─────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
curve_names = list(CURVES.keys())

for ax, curve_name in zip(axes, curve_names):
    subset = [d for d in plot_data if curve_name in d["label"].split(" ")[1]]
    # filter by curve
    subset = [d for d in plot_data if d["label"].endswith(curve_name[:3])]

    for d in subset:
        ax.plot(d["y_grid"], d["v_vals"], label=d["label"].split(" ")[0])

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title(f"Par-swap butterfly shift value\n({curve_name})", fontsize=9)
    ax.set_xlabel("Parallel shift  $y$")
    ax.set_ylabel("$V_{\\mathrm{shift}}(y)$")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

fig.tight_layout()
png_path = os.path.join(RESULTS_DIR, "exp2_shift_value.png")
fig.savefig(png_path, dpi=150)
plt.close(fig)
print(f"Saved: {png_path}")

print("\nEXP2 COMPLETE")
