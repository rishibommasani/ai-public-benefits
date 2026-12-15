"""The composite index figures.

What AI replaces, usefulness of new vs substituted activities, benefits by what AI replaced,
power users, and the index-weights triangle. Every number comes from
outputs/results/composite_index/, written by run_cbi.py and run_index_weights.py:

    fig10_what_ai_replaces           what_ai_replaces
    fig11_new_vs_substituted         usefulness_new_vs_substituted, usefulness_within_respondent
    fig12_benefits_by_replacement    benefits_by_breadth, benefits_gap_by_alternative
    fig13_power_users_gini           power_users_gini, power_users_concentration_curves
    fig30_index_weights_triangle     index_weights_triangle_{grid,points,panels}

Figures go to outputs/figures/. The tables are written by latex_tables/composite_index.py, the
macros for the numbers in the text by latex_macros/composite_index.py.

Run, from the repo root, after those scripts:
    uv run python -m aibenefits.report.figures.composite_index [STEM ...]
"""

import matplotlib.ticker as mticker
import matplotlib.tri as mtri
import numpy as np

from aibenefits.analysis.composite_index.data import (
    SUBSTITUTE_LABELS,
)
from aibenefits.report.utils import io, labels, latex
from aibenefits.report.utils import style as S

SECTION = "composite_index"
ALL_DOMAINS = labels.category("All domains")

# Weights triangle: corners of z(P), z(U), -z(N), and where the LifeVal star sits next to the
# paper's index (it has the same weights on the three parts)
CORNERS = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
STAR_OFFSET = np.array([0.13, 0.07])
WEIGHTS = ["w_b1", "w_b2", "w_minus_h"]
# Reference indexes on the triangle: {index in the points CSV: (legend name, marker, filled)}
REFERENCE_MARKERS = {
    "Benefits index (paper)": ("CBI (paper)", "o", True),
    "Equal z-scores": ("Equal z-scores", "s", False),
    "Inverse covariance": ("Inverse covariance", "^", False),
    "Equal thirds": ("Equal thirds", "D", False),
}
# Marker sizes on the triangle, and in the legend
MARKER_SIZE = {"o": 5.5, "s": 4.2, "^": 4.6, "D": 4.0, "*": 8.5}
LEGEND_MARKER_SIZE = {"o": 5.0, "s": 4.2, "^": 4.6, "D": 4.0, "*": 7.5}
HOLDS, NOT_SIG = S.BLUE, S.GRAY
# Opposite sign to the paper, p < 0.05 (the HAI palette has no red)
REVERSED = "#E34948"


def on_triangle(weights):
    """Positions on the triangle of weights on z(P), z(U), -z(N).

    Each row of weights is mapped to the weighted average of the triangle's CORNERS.

    Args:
        weights: Weights on z(P), z(U), -z(N): one row of three, or an array of such rows.

    Returns:
        An (n, 2) array of (x, y) positions, one per row.
    """
    return np.einsum("ij,jk->ik", np.atleast_2d(weights), CORNERS)


def signed(v, _=None):
    """Format a tick value to one decimal with a typographic minus sign (a tick formatter).

    Args:
        v: The tick value.
        _: The tick position, unused (FuncFormatter passes it).

    Returns:
        The formatted value.
    """
    return f"{v:.1f}".replace("-", "−")


def plot_what_ai_replaces():
    """What AI replaces in each personal-use domain, and whether AI is more useful than it.

    Reads what_ai_replaces.csv: one row per domain (the last is "All domains"), with its n, the
    share (%) that used each alternative in SUBSTITUTE_LABELS before chatbots, and more_useful.
    Panel A is a heatmap of those shares, with the "All domains" row bold and set apart by a
    gap; panel B is a bar per domain of the share saying AI is more useful than what it replaced.

    Returns:
        The matplotlib Figure.
    """
    table = io.load(SECTION, "what_ai_replaces", relabel={"domain": labels.category})
    alternatives = list(SUBSTITUTE_LABELS)
    values = table[alternatives].to_numpy()
    text = [[f"{v:.0f}" for v in row] for row in values]
    is_total = list(table.domain == ALL_DOMAINS)
    y_labels = [
        f"{d}{labels.count_style(f' (n={n:,})')}" for d, n in zip(table.domain, table.n)
    ]
    col_labels = [labels.alternative(SUBSTITUTE_LABELS[a]) for a in alternatives]
    nr = len(table)

    fig = S.figure(width="full", height=3.55)
    gs = fig.add_gridspec(1, 2, width_ratios=[5.0, 1.0], wspace=0.04)
    ax = fig.add_subplot(gs[0])
    bx = fig.add_subplot(gs[1])
    cmap = S.sequential_cmap(S.BLUES[:9])
    bold = [[total] * values.shape[1] for total in is_total]
    S.heatmap(
        ax,
        values,
        y_labels,
        [S.wrap(c, 11) for c in col_labels],
        cmap,
        0,
        75,
        text=text,
        bold=bold,
    )
    # gap above "All domains"
    shift = 0.25
    for p in ax.patches:
        if p.get_y() > nr - 1.6:
            p.set_y(p.get_y() + shift)
    for t in ax.texts:
        if abs(t.get_position()[1] - (nr - 1)) < 1e-9:
            t.set_y(nr - 1 + shift)
    ax.set_yticks(list(range(nr - 1)) + [nr - 1 + shift], y_labels)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(nr - 0.5 + shift, -0.5)
    ax.xaxis.tick_top()
    ax.set_xlabel(
        "Since starting to use the chatbot, the respondent does less of… (%)",
        labelpad=5,
    )
    ax.xaxis.set_label_position("top")
    S.panel_label(ax, "A", x=-0.62, y=1.0, pad_pt=30)

    y = np.arange(nr).astype(float)
    y[-1] += shift
    colors = [S.NAVY if total else S.BLUE for total in is_total]
    bx.barh(y, table.more_useful, height=0.68, color=colors, zorder=2)
    for yi, v, c in zip(y, table.more_useful, colors):
        bx.annotate(
            f"{v:.0f}",
            (v, yi),
            xytext=(2.5, 0),
            textcoords="offset points",
            va="center",
            fontsize=S.SIZE["value"],
            color=c,
        )
    bx.set_ylim(nr - 0.5 + shift, -0.5)
    bx.set_yticks([])
    bx.spines["left"].set_visible(False)
    bx.set_xlim(0, 100)
    bx.xaxis.set_major_locator(mticker.MultipleLocator(50))
    S.value_grid(bx)
    bx.set_xlabel(
        "AI more useful\nthan what it\nreplaced (%)"
    )  # no wider than the panel
    S.panel_label(bx, "B", y=1.0, pad_pt=30)
    return fig


def plot_new_vs_substituted():
    """Usefulness of AI for new vs substituted activities, by domain and within respondent.

    Reads usefulness_new_vs_substituted.csv (domain, the mean usefulness of substituted and new
    activities, and the number of pairs behind each, n_substituted and n_new; the last row is
    "All domains") and usefulness_within_respondent.csv (comparison, share, n_respondents and
    mean_gap). Panel A is a dumbbell plot of the two means per domain with the pair counts beside
    it; panel B is a bar per comparison of the share of respondents.

    Returns:
        The matplotlib Figure.
    """
    a = io.load(
        SECTION, "usefulness_new_vs_substituted", relabel={"domain": labels.category}
    )
    b = io.load(SECTION, "usefulness_within_respondent")
    is_total = list(a.domain == ALL_DOMAINS)
    nr = len(a)
    y = np.arange(nr).astype(float)
    y[-1] += 0.35

    fig = S.figure(width="full", height=3.3)
    gs = fig.add_gridspec(1, 3, width_ratios=[2.0, 0.62, 1.0], wspace=0.04)
    ax = fig.add_subplot(gs[0])
    tx = fig.add_subplot(gs[1], sharey=ax)  # number of pairs behind each mean
    bx = fig.add_subplot(gs[2])
    for yi, s, n in zip(y, a.substituted, a.new):
        ax.plot([s, n], [yi, yi], color=S.GRAY, lw=1.2, zorder=1)
    ax.scatter(
        a.substituted,
        y,
        s=30,
        color=S.BLUE,
        edgecolors="white",
        linewidths=0.5,
        zorder=3,
    )
    ax.scatter(
        a.new,
        y,
        s=28,
        marker="D",
        color=S.LAVENDER,
        edgecolors=S.MAGENTA,
        linewidths=0.6,
        zorder=3,
    )
    ax.axhline((y[-2] + y[-1]) / 2, color=S.INK_3, lw=0.5, ls=(0, (2, 2)))
    ax.set_yticks(y, list(a.domain))
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(y[-1] + 0.5, -0.5)
    ax.set_xlim(0, 4.05)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    S.category_axis(ax)
    S.value_grid(ax)
    ax.set_xlabel("Mean usefulness of AI\n(0 = not useful, 4 = extremely useful)")
    S.legend(
        ax,
        [
            S.marker_handle("o", S.BLUE, "Substituted activity", edge="white"),
            S.marker_handle("D", S.LAVENDER, "New activity", edge=S.MAGENTA, size=4.5),
        ],
        loc="upper left",
    )
    S.panel_label(ax, "A", x=-0.62, pad_pt=6)

    tx.axis("off")
    tx.set_xlim(0, 1)
    columns = [
        (0.48, "Substituted", a.n_substituted, S.BLUE),
        (0.98, "New", a.n_new, S.MAGENTA),
    ]
    tx.annotate(
        "Number of pairs",
        (0.98, 1),
        xycoords="axes fraction",
        xytext=(0, 14),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=S.SIZE["note"],
        color=S.INK_2,
    )
    for x, head, counts, color in columns:
        tx.annotate(
            head,
            (x, 1),
            xycoords="axes fraction",
            xytext=(0, 4),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=S.SIZE["note"],
            color=color,
        )
        for yi, n, total in zip(y, counts, is_total):
            tx.text(
                x,
                yi,
                f"{n}",
                ha="right",
                va="center",
                fontsize=S.SIZE["value"],
                color=color,
                fontweight="bold" if total else "normal",
            )

    colors = [S.PURPLE, S.GRAY, S.BLUE]
    x = np.arange(len(b))
    bx.bar(x, b.share, color=colors, width=0.62, zorder=2)
    for xi, v, c in zip(x, b.share, colors):
        bx.annotate(
            f"{v:.0f}%",
            (xi, v),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=S.SIZE["value"],
            color=S.text_color(c),
        )
    bx.set_xticks(x, [c.replace(" in ", "\nin ") for c in b.comparison])
    bx.tick_params(axis="x", length=0)
    bx.set_ylim(0, 60)
    bx.yaxis.set_major_locator(mticker.MultipleLocator(10))
    S.percent_axis(bx, "y")
    S.value_grid(bx, "y")
    bx.set_ylabel("Respondents")
    n, gap = b.n_respondents.iloc[0], b.mean_gap.iloc[0]
    bx.text(
        0.98,
        0.98,
        f"n = {n}\nmean gap {gap:.2f} points".replace("-", "−"),
        transform=bx.transAxes,
        ha="right",
        va="top",
        fontsize=S.SIZE["note"],
        color=S.INK_2,
    )
    S.panel_label(bx, "B", x=-0.3, pad_pt=6)
    return fig


def plot_benefits_by_replacement():
    """The benefits index by number of domains, and the benefits gap by what AI replaced.

    Reads benefits_by_breadth.csv (domains, series and mean; two series) and
    benefits_gap_by_alternative.csv (row, and the raw and same_breadth gaps in SD). Panel A is
    one line per series of the mean index by number of personal-use domains; panel B is paired
    bars per alternative of the gap between respondents for whom AI replaced it in at least one
    domain and those for whom it never did, raw and at the same number of domains.

    Returns:
        The matplotlib Figure.
    """
    a = io.load(SECTION, "benefits_by_breadth", dtype={"domains": str})
    b = io.load(
        SECTION, "benefits_gap_by_alternative", relabel={"row": labels.alternative}
    )
    fig = S.figure(width="full", height=2.8)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.1)
    ax = fig.add_subplot(gs[0])
    bx = fig.add_subplot(gs[1])

    breadth = list(dict.fromkeys(a.domains))
    position = {d: i + 1 for i, d in enumerate(breadth)}
    series = list(dict.fromkeys(a.series))
    styles = {series[0]: (S.BLUE, "o"), series[1]: (S.PURPLE, "s")}
    for s in series:
        d = a[a.series == s]
        x = d.domains.map(position)
        c, m = styles[s]
        ax.plot(x, d["mean"], color=c, marker=m, markersize=4, lw=1.5, zorder=3)
        ax.annotate(
            S.wrap(s, 24),
            (x.iloc[-1], d["mean"].iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=S.SIZE["value"],
            color=c,
        )
    ax.set_xticks(list(position.values()), breadth)
    ax.set_xlim(0.7, 5.3)
    ax.axhline(0, color=S.INK_3, lw=0.6)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    S.value_grid(ax, "y")
    ax.set_xlabel("Number of personal-use domains")
    ax.set_ylabel("Mean benefits index (SD)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(signed))
    S.panel_label(ax, "A", x=-0.18, pad_pt=6)

    y = np.arange(len(b))
    h = 0.38
    colors = {"Raw": S.LAVENDER, "Same number of domains": S.BLUE}
    for k, (column, s) in enumerate(
        [("raw", "Raw"), ("same_breadth", "Same number of domains")]
    ):
        bx.barh(
            y + (k - 0.5) * h, b[column], height=h * 0.92, color=colors[s], zorder=2
        )
    bx.axvline(0, color=S.INK, lw=0.8)
    bx.set_yticks(y, list(b.row))
    bx.set_ylim(len(b) - 0.5, -0.5)
    S.category_axis(bx)
    S.value_grid(bx)
    bx.spines["left"].set_visible(False)
    bx.xaxis.set_major_locator(mticker.MultipleLocator(0.1))
    bx.xaxis.set_major_formatter(mticker.FuncFormatter(signed))
    bx.set_ylabel("Respondent now does less of…")
    bx.set_xlabel("Benefits gap (SD): AI replaced it\nin at least one domain vs never")
    S.legend(
        bx,
        [
            S.swatch(colors["Raw"], "Raw"),
            S.swatch(colors["Same number of domains"], "Same number of domains"),
        ],
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        ncol=2,
        borderaxespad=0.3,
    )
    S.panel_label(bx, "B", x=-0.5, pad_pt=6)
    return fig


def plot_power_users_gini():
    """Concentration of the benefits index and harms among power users, and their Gini.

    Reads power_users_concentration_curves.csv (measure, x, y) and power_users_gini.csv (by
    measure: the power users' share (%) of respondents, and the Gini coefficient among power
    users and among other users). Panel A shows the concentration curves of CBI and Harms
    against equal shares, with the power users' range shaded; panel B shows bars of the
    within-group Gini coefficients.

    Returns:
        The matplotlib Figure.
    """
    curves = io.load(SECTION, "power_users_concentration_curves")
    table = io.load(SECTION, "power_users_gini").set_index("measure")
    fig = S.figure(width="full", height=2.85)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.12)
    ax = fig.add_subplot(gs[0])
    bx = fig.add_subplot(gs[1])

    # end of the shaded region on the 0-1 x-axis (a position, not a printed number)
    cut = table.loc["Respondents", "power users' share (%)"] / 100
    ax.axvspan(0, cut, color="#F1F1F1", zorder=0, lw=0)
    ax.text(
        cut / 2,
        0.97,
        "Power\nusers",
        ha="center",
        va="top",
        fontsize=S.SIZE["note"] + 0.5,
        color=S.INK_2,
    )
    ax.plot([0, 1], [0, 1], color=S.INK_3, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
    for measure, color in [("CBI", S.BLUE), ("Harms", S.PURPLE)]:
        curve = curves[curves.measure == measure]
        ax.plot(curve.x, curve.y, color=color, lw=1.5, zorder=3)
    S.legend(
        ax,
        [
            S.mpl.lines.Line2D([], [], color=S.BLUE, lw=1.5, label="CBI"),
            S.mpl.lines.Line2D([], [], color=S.PURPLE, lw=1.5, label="Harms"),
            S.mpl.lines.Line2D(
                [], [], color=S.INK_3, lw=0.8, ls=(0, (1, 1.5)), label="Equal shares"
            ),
        ],
        loc="lower right",
        handlelength=1.8,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(mticker.MultipleLocator(0.2))
        axis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    S.value_grid(ax, "both")
    ax.set_xlabel(
        "Cumulative share of respondents\n(power users first, then heaviest users first)"
    )
    ax.set_ylabel("Cumulative share of the total")
    S.panel_label(ax, "A", x=-0.17, pad_pt=6)

    measures = ["CBI", "Harms"]
    groups = [
        ("Power users", "Gini, power users", S.BLUE),
        ("Other users", "Gini, other users", S.LAVENDER),
    ]
    w = 0.36
    x = np.arange(len(measures))
    for k, (_, column, color) in enumerate(groups):
        xx = x + (k - 0.5) * w
        values = table.loc[measures, column]
        bx.bar(xx, values, width=w * 0.94, color=color, zorder=2)
        for xi, v in zip(xx, values):
            bx.annotate(
                f"{v:.2f}",
                (xi, v),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=S.SIZE["value"],
                color=S.text_color(color),
            )
    bx.set_xticks(x, measures)
    bx.tick_params(axis="x", length=0)
    bx.set_ylim(0, 0.7)
    bx.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    S.value_grid(bx, "y")
    bx.set_ylabel("Gini coefficient (within group)")
    S.legend(
        bx, [S.swatch(color, group) for group, _, color in groups], loc="upper left"
    )
    S.panel_label(bx, "B", x=-0.2, pad_pt=6)
    return fig


def plot_index_weights_triangle():
    """Where on the triangle of index weights each main-specification result holds.

    Reads index_weights_triangle_grid.csv (a grid of weights WEIGHTS and, per regressor, 1 where
    its estimate has the paper's sign with p < 0.05), index_weights_triangle_points.csv (the
    weights of the reference indexes) and index_weights_triangle_panels.csv (per panel: the
    regressor, its label, holds_share and lifeval_holds). Each of the 2 x 4 panels shades the
    weightings where the result holds (1), is not significant (0) or is reversed: the opposite
    sign with p < 0.05 (-1), and marks the reference indexes and the LifeVal weights (a star
    next to the paper's index: filled where the result holds under them, red where reversed).
    The reversed class is in the legend only when some panel has it. A panel whose result is not
    significant under the paper's index (baseline_p >= 0.05) says so in place of its share.

    Returns:
        The matplotlib Figure.
    """
    grid = io.load(SECTION, "index_weights_triangle_grid")
    points = io.load(SECTION, "index_weights_triangle_points").set_index("index")
    panels = io.load(SECTION, "index_weights_triangle_panels")
    xy = on_triangle(grid[WEIGHTS].to_numpy(float))
    triangulation = mtri.Triangulation(xy[:, 0], xy[:, 1])
    reference = [
        (on_triangle(points.loc[index, WEIGHTS].to_numpy(float))[0], marker, filled)
        for index, (_, marker, filled) in REFERENCE_MARKERS.items()
    ]
    cbi_xy = reference[0][0]
    star_xy = cbi_xy + STAR_OFFSET

    fig = S.figure(width="full", height=4.3)
    axes = fig.subplots(2, 4)
    # A row with a two-line subtitle sets its titles higher, all together
    two_lines = (
        (panels["baseline_p"] >= 0.05).to_numpy().reshape(axes.shape).any(axis=1)
    )
    for k, (ax, panel) in enumerate(zip(axes.flat, panels.itertuples())):
        status = grid[panel.regressor].to_numpy(float)
        ax.tricontourf(
            triangulation,
            status,
            levels=[-1.5, -0.5, 0.5, 1.5],
            colors=[REVERSED, NOT_SIG, HOLDS],
        )
        ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color=S.INK_2, lw=0.6)
        ax.plot(*np.vstack([cbi_xy, star_xy]).T, color=S.INK, lw=0.6, zorder=3)
        star_face = {1: S.INK, 0: "white", -1: REVERSED}[int(panel.lifeval_holds)]
        marks = [
            (xy_, marker, S.INK if filled else "white")
            for xy_, marker, filled in reference
        ]
        for (x, y), marker, face in marks + [(star_xy, "*", star_face)]:
            ax.plot(
                x,
                y,
                marker=marker,
                markersize=MARKER_SIZE[marker],
                linestyle="",
                markerfacecolor=face,
                markeredgecolor=S.INK,
                markeredgewidth=0.8,
                zorder=4,
            )
        kw = dict(fontsize=S.SIZE["note"], color=S.INK_2)
        ax.text(0.5, np.sqrt(3) / 2 + 0.04, "Harms", ha="center", va="bottom", **kw)
        ax.text(
            0.0, -0.05, "Positive\neffects", ha="left", va="top", linespacing=1.0, **kw
        )
        ax.text(1.0, -0.05, "Usefulness", ha="right", va="top", **kw)
        significant = panel.baseline_p < 0.05
        subtitle = (
            f"holds on {panel.holds_share:.0f}% of weightings"
            if significant
            else f"not significant under the\npaper's index ({latex.p_text(panel.baseline_p).strip('$')})"
        )
        ax.set_title(
            panel.label,
            fontsize=S.SIZE["tick"],
            fontweight="bold",
            pad=22 if two_lines[k // axes.shape[1]] else 13,
            loc="center",
        )
        ax.text(
            0.5,
            1.035,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            linespacing=1.0,
            fontsize=S.SIZE["note"] + 0.3,
            color=S.INK_2,
        )
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.2, 0.96)
        ax.set_aspect("equal")
        ax.axis("off")
    handles = [
        S.swatch(HOLDS, "Same sign as the paper, p < 0.05"),
        S.swatch(NOT_SIG, "Not significant at 5%"),
        *(
            [S.swatch(REVERSED, "Opposite sign, p < 0.05")]
            if (grid[panels["regressor"]] == -1).any().any()
            or (panels["lifeval_holds"] == -1).any()
            else []
        ),
        *[
            S.marker_handle(marker, S.INK, name, size=LEGEND_MARKER_SIZE[marker])
            if filled
            else S.marker_handle(
                marker, "white", name, size=LEGEND_MARKER_SIZE[marker], edge=S.INK
            )
            for name, marker, filled in REFERENCE_MARKERS.values()
        ],
        S.marker_handle(
            "*", S.INK, "LifeVal domain weights: holds", size=LEGEND_MARKER_SIZE["*"]
        ),
        S.marker_handle(
            "*",
            "white",
            "LifeVal domain weights: not significant",
            size=LEGEND_MARKER_SIZE["*"],
            edge=S.INK,
        ),
    ]
    S.legend(fig, handles, loc="outside lower center", ncol=3)
    return fig


FIGURES = [
    ("fig10_what_ai_replaces", plot_what_ai_replaces),
    ("fig11_new_vs_substituted", plot_new_vs_substituted),
    ("fig12_benefits_by_replacement", plot_benefits_by_replacement),
    ("fig13_power_users_gini", plot_power_users_gini),
    ("fig30_index_weights_triangle", plot_index_weights_triangle),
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
