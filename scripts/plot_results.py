"""Plot the DTI of every submission: local CV (5 and 10 km) and public leaderboard.

Reads results/submissions.csv and writes docs/figures/results.png (shown in the README).
R04 is left out because it was never submitted.

Usage (from the repo root): python scripts/plot_results.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SCORES = "results/submissions.csv"
OUT = "docs/figures/results.png"
NAMES = {
    "R01": "Reference U-Net, raw",
    "R02": "Distance to known faults, raw",
    "R03": "Slope gradient, raw",
    "R05": "LightGBM v1 + recipe",
    "R06": "LightGBM v4 + recipe",
    "R07": "LightGBM v5a + recipe",
    "R08": "Reference U-Net + recipe",
    "R09": "U-Net + LightGBM blend + recipe",
    "R10": "Three-way blend + recipe (final)",
}
# column, label, colour, marker (the shape repeats what the colour says)
SERIES = [
    ("public", "Public leaderboard", "#257de0", "o"),
    ("cv_5km", "Local CV, 5 km", "#f47230", "s"),
    ("cv_10km", "Local CV, 10 km", "#00b894", "D"),
]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def main() -> None:
    df = pd.read_csv(SCORES).set_index("id").loc[list(NAMES)]
    y = range(len(df))
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160, layout="constrained")
    cols = [s[0] for s in SERIES]
    ax.hlines(y, df[cols].min(axis=1), df[cols].max(axis=1), color=GRID, lw=2, zorder=1)
    for col, label, color, marker in SERIES:
        ax.scatter(
            df[col], y, s=70, c=color, marker=marker, edgecolors="white", label=label, zorder=3
        )
    for i, score in enumerate(df["public"]):
        right = max(score, df[cols].iloc[i].max())
        ax.text(right + 0.006, i, f"{score:.4f}", va="center", color=INK, fontsize=9)

    ax.set_yticks(y, [f"{i}  {name}" for i, name in NAMES.items()], color=INK)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 0.3)
    ax.set_xlabel("DTI (higher is better); the number is the public score", color=MUTED)
    ax.tick_params(length=0)
    ax.tick_params(axis="x", colors=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    fig.legend(loc="outside upper left", ncols=3, frameon=False, labelcolor=INK)
    fig.savefig(OUT, facecolor="white")


if __name__ == "__main__":
    main()
