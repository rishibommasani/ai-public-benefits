"""Public opinion: current vs three-year impact ratings, and the correlates of the current rating.

Reads outputs/results/public_opinion/, written by run_overall_opinion.py and
run_opinion_predictors.py.
"""

import matplotlib.ticker as mticker
import numpy as np

from aibenefits.report.utils import io
from aibenefits.report.utils import style as S

SECTION = "public_opinion"

# Tick labels by score (1 = strongly negative … 5 = strongly positive).
SHORT_SCORE_LABELS = {
    1: "Strongly neg.",
    2: "Somewhat neg.",
    3: "Neutral",
    4: "Somewhat pos.",
    5: "Strongly pos.",
}

# Rows of the coefficient figure, top to bottom (the `label` column of the M4 table).
COEFFICIENT_ROWS = [
    "Frequency: one category",
    "Weekly time: one category",
    "Breadth: one activity",
    "Claude vs ChatGPT",
    "Gemini vs ChatGPT",
    "CBI: one SD",
]


def plot_impact_crosstab():
    """Heatmap of the three-year impact rating by the current rating.

    Reads overall_crosstab_long (current_score, future_score, row_pct, count); each cell shows the row
    percentage of a current rating that gives each three-year rating, with its count.

    Returns:
        The matplotlib Figure.
    """
    d = io.load(SECTION, "overall_crosstab_long")
    pct = d.pivot(index="current_score", columns="future_score", values="row_pct")
    cnt = d.pivot(index="current_score", columns="future_score", values="count")
    rows = [SHORT_SCORE_LABELS[s] for s in pct.index]
    cols = [SHORT_SCORE_LABELS[s] for s in pct.columns]
    pct, cnt = pct.values, cnt.values
    text = [
        [f"{pct[i, j]:.0f}%\n(n = {cnt[i, j]})" for j in range(pct.shape[1])]
        for i in range(pct.shape[0])
    ]
    fig = S.figure(width="0.7", height=3.0)
    ax = fig.add_subplot()
    S.heatmap(
        ax,
        pct,
        [S.wrap(label, 10) for label in rows],
        [S.wrap(label, 10) for label in cols],
        S.sequential_cmap(S.BLUES[:9]),
        0,
        100,
        text=text,
        fontsize=S.SIZE["value"] - 0.5,
    )
    ax.set_xlabel("Three-year rating")
    ax.set_ylabel("Current rating")
    return fig


def plot_impact_coefficients():
    """Dot-and-interval plot of the M4 coefficients on the current impact score.

    Reads predictors_coefficients_m4 (label, estimate, ci_lo, ci_hi) and draws the rows in
    COEFFICIENT_ROWS, each estimate with its 95% interval and value.

    Returns:
        The matplotlib Figure.
    """
    d = io.load(SECTION, "predictors_coefficients_m4")
    d = d.set_index("label").loc[COEFFICIENT_ROWS].reset_index()
    fig, ax = S.subplots(width="0.7", height=2.8)
    y = np.arange(len(d))
    ax.hlines(y, d.ci_lo, d.ci_hi, color=S.BLUE, lw=1.4, zorder=2)
    ax.scatter(
        d.estimate, y, s=26, color=S.BLUE, edgecolors="white", linewidths=0.5, zorder=3
    )
    # each value sits past the end of its interval away from zero, clear of the zero line
    for yi, v, lo, hi in zip(y, d.estimate, d.ci_lo, d.ci_hi):
        label = f"{v:.2f}".replace("-0.00", "0.00").replace("-", "−")
        ax.annotate(
            label,
            (hi if v >= 0 else lo, yi),
            xytext=(4 if v >= 0 else -4, 0),
            textcoords="offset points",
            ha="left" if v >= 0 else "right",
            va="center",
            fontsize=S.SIZE["value"],
            color=S.BLUE,
        )
    ax.axvline(0, color=S.INK, lw=0.7)
    ax.set_yticks(y, list(d.label))
    ax.set_ylim(len(d) - 0.5, -0.5)
    ax.set_xlim(d.ci_lo.min() - 0.1, d.ci_hi.max() + 0.1)  # room for the value labels
    ax.xaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace("-", "−"))
    )
    S.category_axis(ax)
    S.value_grid(ax)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Adjusted difference in current impact score (1–5)")
    return fig


FIGURES = [
    ("fig28_impact_crosstab", plot_impact_crosstab),
    ("fig29_impact_coefficients", plot_impact_coefficients),
]


def main(argv=None):
    """Draw and save the FIGURES.

    Args:
        argv: Command-line arguments: optional figure stems to make only those (None reads
            sys.argv; no stems makes all).
    """
    io.build(FIGURES, argv)


if __name__ == "__main__":
    main()
