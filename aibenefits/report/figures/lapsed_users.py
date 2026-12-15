"""Lapsed users compared with current and light current users: figures.

The figures read outputs/results/lapsed_users/ (run_group_comparisons.py): group_sizes,
group_profile, group_benefits_harms, group_measures and group_chatbots_tried. The table is
written by latex_tables/lapsed_users.py.

Run, from the repo root, after run_group_comparisons.py:
    uv run python -m aibenefits.report.figures.lapsed_users [STEM ...]
"""

import matplotlib as mpl
import matplotlib.ticker as mticker
import numpy as np

from aibenefits.report.utils import io, labels
from aibenefits.report.utils import style as S

SECTION = "lapsed_users"
GROUPS = ["current", "light", "lapsed"]
COLORS = S.GROUP_COLORS
MARKERS = S.GROUP_MARKERS
GROUP_LABELS = {
    "current": "Current users",
    "light": "Light current users",
    "lapsed": "Lapsed users",
    "all": "All users",
}
# Profile panels and their rows, top to bottom
PROFILE_ROWS = {
    "demographics": (
        "(a) Demographic characteristics",
        [
            ("age_18_34", "Age 18–34"),
            ("female", "Female"),
            ("ba_plus", "Bachelor's degree or more"),
            ("income=100k+", "Household income $100k+"),
            ("party=Republican", "Republican"),
        ],
    ),
    "breadth": (
        "(b) Narrowness of use",
        [
            ("tried_one", "Tried only one chatbot"),
            ("tried_3plus", "Tried 3+ of the five named chatbots"),
            ("second_chatbot", "Regularly uses a second chatbot"),
            ("domains_3plus", "3+ personal-use domains"),
            ("domains_none", "No personal-use domain selected"),
            ("work_use", "Uses chatbot for work"),
            ("tenure_1y", "Has used chatbots 1+ year"),
        ],
    ),
}
EFFECT_BLOCKS = [
    ("benefit", "Positive effects reported (select all that apply)"),
    ("negative", "Negative effects reported (select all that apply)"),
]
# Lapsed-vs-current measures (line breaks written as the two characters \n, as labels.measure expects)
MEASURE_LABELS = {
    "positive_now": "Chatbot use is\\npositive for them",
    "positive_future": "Expects chatbots to be\\npositive for them\\nover the next 3 years",
    "second_chatbot": "Regularly uses a\\nsecond chatbot",
    "tried_3plus": "Has tried three\\nor more chatbots",
    "benefits_3plus": "Reports three or\\nmore benefits",
}
TRIED_SHADES = ["#DFF3FF", "#9EC9E0", "#5AA2C8", "#1C78B9", "#124378"]


def _edge(c):
    """The marker edge color for a fill color: blue on the light-blue fill, white otherwise.

    Args:
        c: A fill color.

    Returns:
        The edge color, a hex string.
    """
    return "#1A9AD6" if c == S.LIGHT_BLUE else "white"


def _sizes():
    """The number of respondents in each group.

    Returns:
        A Series of n (from group_sizes) indexed by group.
    """
    return io.load(SECTION, "group_sizes").set_index("group").n


def _group_label(sizes, g):
    """A group's legend label with its size.

    Args:
        sizes: The group sizes, from _sizes.
        g: A group key of GROUP_LABELS.

    Returns:
        "Lapsed users (n = 121)".
    """
    return f"{GROUP_LABELS[g]} (n = {sizes[g]})"


def plot_profile():
    """Dot plot of demographics and narrowness of use by group.

    Reads group_profile (panel, variable, group, share_pct): one panel per entry of PROFILE_ROWS, with a
    marker per group and a tick for all users.

    Returns:
        The matplotlib Figure.
    """
    d = io.load(SECTION, "group_profile")
    sizes = _sizes()
    fig, axes = S.subplots(1, 2, width="full", height=3.1)
    for ax, (panel, (title, rows)) in zip(axes, PROFILE_ROWS.items()):
        sub = d[d.panel == panel]
        wide = sub.pivot_table(
            index="variable", columns="group", values="share_pct"
        ).loc[[variable for variable, _ in rows]]
        y = np.arange(len(rows))
        for g, dy in zip(GROUPS, (-0.2, 0.0, 0.2)):
            ax.scatter(
                wide[g],
                y + dy,
                s=24,
                marker=MARKERS[g],
                color=COLORS[g],
                edgecolors=_edge(COLORS[g]),
                linewidths=0.5,
                zorder=3,
                clip_on=False,
            )
        ax.scatter(
            wide["all"], y, marker="|", s=150, color=S.INK, linewidths=1.1, zorder=2
        )
        ax.set_yticks(y, [label for _, label in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        for yi in y[:-1]:
            ax.axhline(yi + 0.5, color="#F2F2F2", lw=0.5, zorder=0)
        ax.set_xlim(0, 80)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(20))
        S.percent_axis(ax)
        S.category_axis(ax)
        S.value_grid(ax)
        ax.set_xlabel("Share of users")
        S.panel_title(ax, title)
    handles = [
        S.marker_handle(
            MARKERS[g], COLORS[g], _group_label(sizes, g), edge=_edge(COLORS[g])
        )
        for g in GROUPS
    ]
    handles.append(S.tick_handle(_group_label(sizes, "all")))
    S.legend(fig, handles, loc="outside lower center", ncol=4)
    return fig


# The height of a shaded cell of the benefits and negative effects table, in rows
CELL_HEIGHT = 0.88


def plot_benefits_negatives():
    """Table-style heatmap of the positive and negative effects reported, by group.

    Reads group_benefits_harms (block, item, group, row_type, value, diff_vs_current): one block per
    entry of EFFECT_BLOCKS; each item cell shows the group's share, shaded by its gap from current
    users, and "average" rows show the value without shading.

    Returns:
        The matplotlib Figure.
    """
    d = io.load(SECTION, "group_benefits_harms", relabel={"item": labels.effect})
    sizes = _sizes()
    rows = []  # (kind, label, values by group)
    for key, title in EFFECT_BLOCKS:
        rows.append(("header", title, None))
        sub = d[d.block == key]
        for item in dict.fromkeys(sub["item"]):
            r = sub[sub["item"] == item].set_index("group")
            rows.append((r.row_type.iloc[0], item, r))
        rows.append(("space", "", None))
    rows = rows[:-1]

    heights = {"header": 1.3, "item": 1.0, "any": 1.0, "average": 1.15, "space": 0.5}
    ys, y = [], 0.0
    for kind, _, _ in rows:
        h = heights[kind]
        ys.append(y + h / 2)
        y += h
    total = y

    fig = S.figure(width="full", height=5.6, layout=None)
    ax = fig.add_axes([0.42, 0.01, 0.57, 0.86])
    cax = fig.add_axes([0.5, 0.955, 0.41, 0.012])
    cmap = S.diverging_cmap()
    norm = mpl.colors.Normalize(-40, 40)
    col_x = {g: i for i, g in enumerate(GROUPS)}
    for (kind, label, r), yc in zip(rows, ys):
        if kind == "header":
            ax.text(
                -0.62,
                yc + 0.1,
                label,
                ha="right",
                va="center",
                fontweight="bold",
                fontsize=S.SIZE["tick"],
            )
            continue
        if kind == "space":
            continue
        ax.text(
            -0.62,
            yc,
            label,
            ha="right",
            va="center",
            fontsize=S.SIZE["tick"],
            fontweight="bold" if kind == "average" else "normal",
            linespacing=1.1,
        )
        for g in GROUPS:
            row = r.loc[g]
            x = col_x[g]
            if kind == "average":
                ax.text(
                    x,
                    yc,
                    f"{row.value:.1f}",
                    ha="center",
                    va="center",
                    fontweight="bold",
                    fontsize=S.SIZE["tick"],
                )
                continue
            fill = cmap(norm(row.diff_vs_current))
            ax.add_patch(
                mpl.patches.Rectangle(
                    (x - 0.46, yc - CELL_HEIGHT / 2),
                    0.92,
                    CELL_HEIGHT,
                    facecolor=fill,
                    edgecolor="none",
                )
            )
            ax.text(
                x,
                yc,
                f"{row.value:.0f}%",
                ha="center",
                va="center",
                fontsize=S.SIZE["value"],
                color=S.ink_on(fill),
            )
    for g in GROUPS:
        ax.text(
            col_x[g],
            -0.75,
            S.wrap(GROUP_LABELS[g], 20),
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=S.SIZE["tick"],
            linespacing=1.05,
        )
        ax.text(
            col_x[g],
            -0.1,
            f"n = {sizes[g]}",
            ha="center",
            va="bottom",
            fontsize=S.SIZE["note"],
            color=S.INK_2,
        )
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(total, -2.0)
    ax.axis("off")
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm, cmap),
        cax=cax,
        orientation="horizontal",
        ticks=[-40, 0, 40],
    )
    cb.outline.set_visible(False)
    cb.ax.set_xticklabels(["−40 pts", "Same as current users", "+40 pts"])
    cb.ax.tick_params(labelsize=S.SIZE["note"], length=0, pad=2)
    cb.ax.set_title(
        "Shading: gap from current users (percentage points)",
        fontsize=S.SIZE["note"],
        pad=3,
        loc="center",
        fontweight="normal",
    )
    return fig


def plot_lapsed_vs_current():
    """Grouped bar chart of the MEASURE_LABELS measures by group.

    Reads group_measures (group, measure, share_pct).

    Returns:
        The matplotlib Figure.
    """
    d = io.load(SECTION, "group_measures")
    sizes = _sizes()
    measures = list(MEASURE_LABELS)
    fig, ax = S.subplots(width="full", height=2.8)
    w = 0.26
    x = np.arange(len(measures))
    for k, g in enumerate(GROUPS):
        sub = d[d.group == g].set_index("measure").loc[measures]
        xx = x + (k - 1) * w
        ax.bar(
            xx,
            sub.share_pct,
            width=w * 0.92,
            color=COLORS[g],
            zorder=2,
            label=_group_label(sizes, g),
        )
        for xi, v in zip(xx, sub.share_pct):
            ax.annotate(
                f"{v:.0f}%",
                (xi, v),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=S.SIZE["value"],
                color=S.text_color(COLORS[g]),
            )
    ax.set_xticks(
        x, [labels.measure(MEASURE_LABELS[m]).replace("\\n", "\n") for m in measures]
    )
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(20))
    S.percent_axis(ax, "y")
    S.value_grid(ax, "y")
    ax.set_ylabel("Share of group")
    S.legend(
        ax,
        [S.swatch(COLORS[g], _group_label(sizes, g)) for g in GROUPS],
        loc="upper right",
    )
    return fig


def plot_chatbots_tried():
    """Two panels: the number of chatbots ever tried, and the share regularly using a second chatbot.

    Reads group_chatbots_tried (group, measure, n_chatbots, value): the n_tried rows give the stacked
    distribution of panel (a), annotated with the avg_tried average; the second_chatbot rows give the
    bars of panel (b).

    Returns:
        The matplotlib Figure.
    """
    d = io.load(SECTION, "group_chatbots_tried")
    sizes = _sizes()
    dist = d[d.measure == "n_tried"]
    avg = d[d.measure == "avg_tried"].set_index("group").value
    second = d[d.measure == "second_chatbot"].set_index("group").value
    fig = S.figure(width="full", height=2.3)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.08)
    ax = fig.add_subplot(gs[0])
    bx = fig.add_subplot(gs[1])
    y = np.arange(len(GROUPS))
    for yi, g in zip(y, GROUPS):
        sub = dist[dist.group == g].sort_values("n_chatbots")
        left = 0.0
        for k, r in enumerate(sub.itertuples()):
            ax.barh(
                yi,
                r.value,
                left=left,
                height=0.58,
                color=TRIED_SHADES[k],
                edgecolor="white",
                linewidth=0.6,
            )
            if r.value >= 6:
                ax.text(
                    left + r.value / 2,
                    yi,
                    f"{r.value:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=S.SIZE["value"] - 0.3,
                    color=S.ink_on(TRIED_SHADES[k]),
                )
            left += r.value
        ax.annotate(
            f"{avg[g]:.1f} avg",
            (100, yi),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=S.SIZE["value"],
            fontweight="bold",
        )
    ax.set_yticks(y, [f"{GROUP_LABELS[g]}\nn = {sizes[g]}" for g in GROUPS])
    ax.set_ylim(len(GROUPS) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(25))
    S.percent_axis(ax)
    S.category_axis(ax)
    ax.set_xlabel("Share of group (of the five named chatbots)")
    S.panel_title(ax, "(a) Number of chatbots ever tried")
    S.legend(
        fig,
        [
            S.swatch(c, f"{k} chatbot" + ("s" if k > 1 else ""))
            for k, c in enumerate(TRIED_SHADES, 1)
        ],
        loc="outside lower center",
        ncol=5,
        columnspacing=1.2,
    )

    for yi, g in zip(y, GROUPS):
        v = second[g]
        bx.barh(yi, 100, height=0.42, color=S.BAR_TRACK)
        bx.barh(yi, v, height=0.42, color=S.BLUE)
        bx.annotate(
            f"{v:.0f}%",
            (100, yi),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=S.SIZE["value"],
            color=S.BLUE,
            fontweight="bold",
        )
    bx.set_ylim(len(GROUPS) - 0.5, -0.5)
    bx.set_yticks([])
    bx.spines["left"].set_visible(False)
    bx.set_xlim(0, 100)
    bx.xaxis.set_major_locator(mticker.MultipleLocator(25))
    S.percent_axis(bx)
    bx.set_xlabel("Besides the one they use most")
    S.panel_title(bx, "(b) Regularly uses a second chatbot")
    return fig


FIGURES = [
    ("fig24_lapsed_profile", plot_profile),
    ("fig25_lapsed_benefits_negatives", plot_benefits_negatives),
    ("fig26_lapsed_vs_current", plot_lapsed_vs_current),
    ("fig27_lapsed_chatbots_tried", plot_chatbots_tried),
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
