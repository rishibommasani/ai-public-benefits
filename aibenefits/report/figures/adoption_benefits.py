"""Figures on household chatbot use and its positive effects.

The figures cover time spent, activity adoption, co-occurrence and breadth, positive effects,
usefulness, and their national scale.

Every number drawn comes from outputs/results/adoption_benefits/ (run_activity_use.py and
run_effects.py).
"""

import matplotlib as mpl
import matplotlib.ticker as mticker
import numpy as np

from aibenefits.report.utils import io, labels
from aibenefits.report.utils import style as S

SECTION = "adoption_benefits"

# Short column labels of the weekly-time bins, by USE_TIME_WEEK option number
TIME_LABELS = {
    1: "<15 min",
    2: "15–30 min",
    3: "30–60 min",
    4: "1–3 hr",
    5: "3–5 hr",
    6: "5–10 hr",
    7: "10–20 hr",
    8: ">20 hr",
}
# The two series of the adoption-and-usefulness figure: (series, color, title, x label)
USEFULNESS_PANELS = [
    ("adoption", S.BLUE, "(a) Adoption", "Share of current users (n = {n})"),
    (
        "very_useful",
        S.LAVENDER,
        "(b) Very/extremely useful",
        "Share of the category’s users who rated it",
    ),
]


def _pct_axis(ax, lim, step, axis="x"):
    """Set a percentage axis from 0 to lim with a tick every step.

    Args:
        ax: The axes.
        lim: The axis maximum, in percent.
        step: The tick spacing, in percent.
        axis: "x" or "y".
    """
    set_lim = ax.set_xlim if axis == "x" else ax.set_ylim
    set_lim(0, lim)
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_locator(
        mticker.MultipleLocator(step)
    )
    S.percent_axis(ax, axis)


def plot_time_spent():
    """Heatmap of weekly time spent by frequency of use, as row percentages.

    Each frequency's row of shares is followed by its share of the sample in a right
    column, and the last row (all frequencies) sits below the others; both margins are
    bold and set apart by a gap.

    Returns:
        The matplotlib Figure.
    """
    d = io.load(SECTION, "time_spent_crosstab")
    rows = d.drop_duplicates("row_order").sort_values("row_order")
    cols = d.drop_duplicates("time_number").sort_values("time_number")
    values = d.pivot(index="row_order", columns="time_number", values="row_pct").values
    nr, nc = values.shape
    col_labels = [TIME_LABELS[t] for t in cols.time_number]
    # both margins are drawn the same way: a bottom row and a right column, set apart by a gap
    gap = 0.18
    values = np.column_stack(
        [values, rows.row_share_pct]
    )  # each frequency's share of the sample

    fig, ax = S.subplots(width="full", height=2.75)
    cmap = S.sequential_cmap(S.BLUES[:8])
    text = [[("0%" if v == 0 else f"{v:.1f}%") for v in row] for row in values]
    bold = [[i == nr - 1 or j == nc for j in range(nc + 1)] for i in range(nr)]
    S.heatmap(
        ax,
        values,
        list(rows.frequency),
        col_labels + ["All\nrespondents"],
        cmap,
        0,
        100,
        text=text,
        bold=bold,
    )
    for p in ax.patches:
        p.set_xy(
            (
                p.get_x() + gap * (p.get_x() > nc - 0.6),
                p.get_y() + gap * (p.get_y() > nr - 1.6),
            )
        )
    for t in ax.texts:
        x, y = t.get_position()
        t.set_position((x + gap * (x == nc), y + gap * (y == nr - 1)))
    ax.set_xlim(-0.5, nc + 0.5 + gap)
    ax.set_ylim(nr - 0.5 + gap, -0.5)
    ax.set_xticks(list(range(nc)) + [nc + gap], col_labels + ["All\nrespondents"])
    ax.set_yticks(list(range(nr - 1)) + [nr - 1 + gap], list(rows.frequency))
    ax.xaxis.tick_top()
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="x", labeltop=True, labelbottom=False, pad=3)
    ax.set_xlabel("Weekly time spent using chatbots", labelpad=6)
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Frequency of use", labelpad=6)
    return fig


def plot_activity_adoption():
    """Bar chart of the share of current users who use a chatbot for each activity category.

    Returns:
        The matplotlib Figure, with 95% CIs as error bars.
    """
    d = io.load(SECTION, "activity_adoption", relabel={"label": labels.category})
    fig, ax = S.subplots(width="full", height=3.0)
    S.barh(
        ax,
        [S.wrap(label, 44) for label in d.label],
        d.share_pct,
        color=S.BLUE,
        xerr=(d.lo_pct, d.hi_pct),
        value_fmt=lambda v: f"{v:.1f}%",
    )
    _pct_axis(ax, 70, 10)
    ax.set_xlabel(f"Share of current users (n = {d.n.iloc[0]})")
    return fig


def plot_activity_cooccurrence():
    """Heatmap of how often two activity categories are used together.

    Below the diagonal each cell is the pair's lift (1 at independence), above it the phi
    correlation; a cell the results leave blank is gray.

    Returns:
        The matplotlib Figure.
    """
    d = io.load(
        SECTION,
        "activity_cooccurrence",
        relabel={"row_label": labels.category, "col_label": labels.category},
    )
    lift = d.pivot(index="i", columns="j", values="lift").values
    phi = d.pivot(index="i", columns="j", values="phi").values
    shown = d.pivot(index="i", columns="j", values="shown").values
    names = d[d.i == d.j].sort_values("i").row_label.tolist()
    n = len(names)
    row_labels = [f"{name}  {i}" for i, name in enumerate(names, 1)]

    fig, ax = S.subplots(width="full", height=3.1)
    blues = S.sequential_cmap(S.BLUES[0:9:2])
    purples = S.sequential_cmap(["#FBF2FE", S.LAVENDER, S.MAGENTA, S.PURPLE])
    lift_norm = mpl.colors.Normalize(1.0, 2.5)
    phi_norm = mpl.colors.Normalize(0.0, 0.45)
    for i in range(n):
        for j in range(n):
            if shown[i, j] == "lift":
                fill, label = blues(lift_norm(lift[i, j])), f"{lift[i, j]:.2f}×"
            elif shown[i, j] == "phi":
                fill, label = purples(phi_norm(phi[i, j])), f"{phi[i, j]:.2f}"
            else:
                fill, label = S.LIGHT_GRAY, "–"
            ax.add_patch(
                mpl.patches.Rectangle(
                    (j - 0.5, i - 0.5),
                    1,
                    1,
                    facecolor=fill,
                    edgecolor="white",
                    linewidth=1.5,
                )
            )
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=S.SIZE["value"] - 0.3,
                color=S.ink_on(fill) if i != j else S.INK_3,
            )
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(range(n), [str(i) for i in range(1, n + 1)])
    ax.set_yticks(range(n), row_labels)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    S.legend(
        fig,
        [
            S.swatch(S.BLUES[4], "Below diagonal: lift (1× = independence)"),
            S.swatch(S.MAGENTA, "Above diagonal: correlation (φ = 0 at independence)"),
        ],
        loc="outside lower center",
        ncol=2,
    )
    return fig


def plot_breadth():
    """Bar chart of the share of current users by number of activity categories used.

    Returns:
        The matplotlib Figure, with 95% CIs as error bars.
    """
    d = io.load(SECTION, "breadth")
    fig, ax = S.subplots(width="full", height=2.6)
    ax.bar(d.n_categories, d.share_pct, color=S.BLUE, width=0.62, zorder=2)
    ax.errorbar(
        d.n_categories,
        d.share_pct,
        yerr=[d.share_pct - d.lo_pct, d.hi_pct - d.share_pct],
        fmt="none",
        ecolor=S.INK_2,
        elinewidth=0.7,
        capsize=2,
        capthick=0.7,
        zorder=3,
    )
    for x, v, hi in zip(d.n_categories, d.share_pct, d.hi_pct):
        ax.annotate(
            f"{v:.1f}%",
            (x, hi),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=S.SIZE["value"],
            color=S.BLUE,
        )
    ax.set_xticks(d.n_categories)
    ax.tick_params(axis="x", length=0)
    _pct_axis(ax, 24, 5, axis="y")
    S.value_grid(ax, "y")
    ax.set_xlim(-0.6, 10.6)
    ax.set_xlabel("Number of household activity categories")
    ax.set_ylabel(f"Share of current users (n = {d.n.iloc[0]})")
    return fig


def plot_positive_effects():
    """Bar chart of the share of respondents reporting each positive effect.

    Returns:
        The matplotlib Figure, with 95% CIs as error bars.
    """
    d = io.load(SECTION, "positive_effects", relabel={"label": labels.effect})
    fig, ax = S.subplots(width="full", height=2.7)
    S.barh(
        ax,
        d.label,
        d.share_pct,
        color=S.BLUE,
        xerr=(d.lo_pct, d.hi_pct),
        value_fmt=lambda v: f"{v:.1f}%",
    )
    _pct_axis(ax, 100, 10)
    ax.set_xlabel(f"Respondents reporting the effect (n = {d.n.iloc[0]})")
    return fig


def plot_adoption_and_usefulness():
    """Adoption and very/extremely useful ratings by activity category, in two panels.

    The two rates have different denominators (all users vs users of that activity), so
    they are not drawn side by side within an activity. Categories are ordered by adoption.

    Returns:
        The matplotlib Figure.
    """
    d = io.load(SECTION, "activity_usefulness", relabel={"label": labels.category})
    activities = list(dict.fromkeys(d.label))  # ordered by adoption
    fig, axes = S.subplots(
        1, 2, width="full", height=3.0, sharey=True, gridspec_kw={"wspace": 0.08}
    )
    for ax, (series, color, title, xlabel) in zip(axes, USEFULNESS_PANELS):
        sub = d[d.series == series].set_index("label").loc[activities]
        S.barh(
            ax,
            activities,
            sub.share_pct,
            color=color,
            height=0.6,
            xerr=(sub.lo_pct, sub.hi_pct),
            value_fmt=lambda v: f"{v:.1f}%",
        )
        _pct_axis(ax, 100, 20)
        ax.set_xlabel(xlabel.format(n=sub.n.iloc[0]))
        S.panel_title(ax, title)
    axes[1].tick_params(axis="y", labelleft=False)
    return fig


def _national(d, color, title):
    """Bar chart of estimated US adults, in millions, with a bold summary row on top.

    The figure is half-width with fixed margins (no tight bbox) so the two national figures
    align side by side.

    Args:
        d: Rows with label, adults_m, lo_m and hi_m; the first row is the summary.
        color: The bar color.
        title: The panel title, whose letter is drawn in the top-left corner.

    Returns:
        The matplotlib Figure.
    """
    fig = S.figure(width="half", height=3.5, layout=None)
    ax = fig.add_axes([0.47, 0.13, 0.46, 0.77])
    fig.hai_tight = False
    labels_wrapped = [S.wrap(label, 26) for label in d.label]
    y = np.arange(len(d)).astype(float)
    y[1:] += 0.6  # gap below the summary row
    ax.barh(y, d.adults_m, height=0.62, color=color, zorder=2)
    ax.errorbar(
        d.adults_m,
        y,
        xerr=[d.adults_m - d.lo_m, d.hi_m - d.adults_m],
        fmt="none",
        ecolor=S.INK_2,
        elinewidth=0.6,
        capsize=1.5,
        capthick=0.6,
        zorder=3,
    )
    for yi, v, hi in zip(y, d.adults_m, d.hi_m):
        ax.annotate(
            f"{v:.1f}M",
            (hi, yi),
            xytext=(2.5, 0),
            textcoords="offset points",
            va="center",
            fontsize=S.SIZE["value"],
            color=S.text_color(color),
        )
    ax.axhline(0.8, color=S.INK_3, lw=0.5, ls=(0, (2, 2)))
    ax.set_yticks(y, labels_wrapped)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(y[-1] + 0.5, -0.5)
    S.category_axis(ax)
    S.value_grid(ax)
    ax.set_xlim(0, 150)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(50))
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.0f}M")
    )
    ax.set_xlabel("Estimated US adults")
    # inset by the 0.04 in pad that tight figures get (savefig.pad_inches)
    fig.text(
        0.04 / fig.get_figwidth(),
        0.985,
        S.panel_letter(title),
        ha="left",
        va="top",
        fontsize=S.SIZE["panel"],
        fontweight="bold",
    )
    return fig


def plot_national_positive_effects():
    """Estimated US adults reporting each positive effect.

    Returns:
        The matplotlib Figure.
    """
    d = io.load(SECTION, "national_positive_effects", relabel={"label": labels.effect})
    return _national(d, S.BLUE, "(a) Positive effects")


def plot_national_adoption_and_usefulness():
    """Estimated US adults who find a chatbot very/extremely useful, by activity category.

    Returns:
        The matplotlib Figure.
    """
    d = io.load(
        SECTION, "national_activity_usefulness", relabel={"label": labels.category}
    )
    return _national(d, S.LAVENDER, "(b) Very/extremely useful, by category")


FIGURES = [
    ("fig03_time_spent", plot_time_spent),
    ("fig04_activity_adoption", plot_activity_adoption),
    ("fig05_activity_cooccurrence", plot_activity_cooccurrence),
    ("fig06_breadth", plot_breadth),
    ("fig07_positive_effects", plot_positive_effects),
    ("fig08_adoption_and_usefulness", plot_adoption_and_usefulness),
    ("fig09a_national_positive_effects", plot_national_positive_effects),
    ("fig09b_national_adoption_and_usefulness", plot_national_adoption_and_usefulness),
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
