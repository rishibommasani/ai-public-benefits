"""Users compared by their most-used chatbot: figures.

Adoption funnel, profile, use cases, benefits, effects, successive controls and homing reasons.
Every number drawn comes from outputs/results/developers/, written by
aibenefits.analysis.developers.run_compare_chatbots. The tables are written by
latex_tables/developers.py.

Run, from the repo root, after run_compare_chatbots.py:
    uv run python -m aibenefits.report.figures.developers [STEM ...]
"""

import matplotlib.ticker as mticker
import numpy as np

from aibenefits.analysis.developers.data import DEV_MAIN
from aibenefits.report.utils import io, labels
from aibenefits.report.utils import style as S

SECTION = "developers"
COLORS = S.CHATBOT_COLORS
MARKERS = S.CHATBOT_MARKERS

# Adoption funnel stages: (column of adoption_funnel.csv, label)
STAGES = [
    ("aware", "Heard of it"),
    ("tried", "Ever tried"),
    ("used_past_month", "Used in past month"),
    ("most_used", "Most-used chatbot"),
    ("most_used_and_pays", "Most-used and pays personally"),
]
# Funnel labels: vertical nudge (points) of the chatbot names at the line ends where two
# lines end close together, and the chatbots whose most-used share is printed above-right of
# the point (below-left otherwise) to keep clear of a neighboring line's label
NAME_NUDGE = {"Gemini": 4, "Claude": -4, "Grok": 2, "Meta AI": -5}
SHARE_ABOVE = {"Meta AI"}
# Profile rows: (panel, measure in profile_by_chatbot.csv, label)
PROFILE_ROWS = [
    ("a", "Age 18-34", "Age 18–34"),
    ("a", "Age 55+", "Age 55+"),
    ("a", "Male", "Male"),
    ("a", "Bachelor's+", "Bachelor's degree or more"),
    ("a", "Republican", "Republican"),
    ("a", "Computer occupation", "Computer occupation"),
    ("b", "Uses daily or more", "Uses chatbots daily or more"),
    ("b", "3+ hours a week", "Uses chatbots 3+ hours a week"),
    ("b", "Using chatbots 2+ years", "Has used chatbots 2+ years"),
    ("b", "Pays personally", "Pays personally"),
    (
        "b",
        "Employer pays",
        "Employer pays, named chatbots",
    ),  # its payer question: not "Other"
    ("b", "Uses it for work frequently", "Uses it frequently for work"),
    ("b", "Regularly uses a second chatbot", "Regularly uses a second chatbot"),
]
PROFILE_PANELS = {"a": "(a) Demographic characteristics", "b": "(b) Usage patterns"}
# Open-ended "most important use" field: group heading
THEME_GROUPS = {
    "personal_text": "Outside work",
    "work_text": "At work (work users only)",
}
# Open-ended rows: (field, theme in themes_by_chatbot.csv, label)
THEME_ROWS = [
    ("personal_text", "info_search", "Information lookup"),
    ("personal_text", "personal_advice", "Personal advice"),
    ("personal_text", "health", "Health"),
    ("personal_text", "cooking", "Cooking and meal planning"),
    ("work_text", "writing_comm", "Writing and communication"),
    ("work_text", "coding", "Coding"),
]
EFFECT_LABELS = {
    "curious": "Increased curiosity",
    "confidence": "Confidence to attempt new things",
    "less_isolated": "Less isolated or more supported",
    "communicate": "Improved communication",
    "more_control": "Greater sense of control",
    "saved_time": "Saved time",
    "saved_money": "Saved money",
    "less_anxiety": "Reduced anxiety or stress",
    "incorrect_info": "Incorrect information",
    "regret": "Regretted decision",
    "less_capable": "Reduced capability",
    "losing_skills": "Skill loss",
    "too_much_time": "More time than intended",
    "data_privacy": "Data privacy concern",
    "biased": "Biased or offensive responses",
    "dependent": "Emotional dependence",
    "pushed": "Steered toward a product or view",
    "stigma": "Stigma from others",
    "felt_worse": "Felt worse about oneself",
}
EFFECT_PANELS = {"positive": "(a) Positive effects", "negative": "(b) Negative effects"}
REASON_LABELS = {
    "r1_familiar": "Most familiar and comfortable",
    "r1_style": "Preferred response style",
    "r1_accurate": "More accurate or trustworthy",
    "r1_cheaper": "Lower cost",
    "r1_reputation": "Developer's reputation",
    "r1_emotions": "Better understands emotions",
    "r1_trustdata": "Trust developer with data",
    "r1_noreason": "No specific reason",
    "r2_tasks": "Different chatbots for different tasks",
    "r2_unsatisfied": "Switch when unsatisfied with a response",
    "r2_verify": "Verify one with the other",
    "r2_limits": "Switch when usage limits are reached",
    "r2_workpersonal": "One for work, one for personal use",
    "r2_noreason": "No specific reason",
}
REASON_PANELS = {
    "r1_": "(a) Reasons for using one chatbot",
    "r2_": "(b) Reasons for using two chatbots",
}
SPECIFICATIONS = {
    0: "Chatbot only",
    1: "+ Demographics",
    2: "+ Usage",
    3: "+ Use cases",
}
# Successive-controls panels: (outcome in benefits_successive_controls.csv, title, x label,
# null value, x scale)
SUCCESSIVE_PANELS = [
    ("CBI (SD)", "(a) Benefits index", "SD", 0, "linear"),
    ("Usefulness (0-4)", "(b) Usefulness", "Scale points (0–4)", 0, "linear"),
    (
        "Incorrect information (aOR)",
        "(c) Incorrect information",
        "Adjusted odds ratio (log scale)",
        1,
        "log",
    ),
]


def _edge(color):
    """The marker edge color for a fill color.

    Light fills get a darker outline of the same hue (magenta on lavender, gray on gray); dark fills a
    white ring.

    Args:
        color: A fill color.

    Returns:
        The edge color.
    """
    return (
        S.MAGENTA
        if color == S.LAVENDER
        else ("#8A8A8A" if color == S.GRAY else "white")
    )


def _chatbot_handles(legend_labels=None, include=DEV_MAIN):
    """Legend marker handles, one per chatbot.

    Args:
        legend_labels: Labels by chatbot (default: the chatbot names).
        include: The chatbots to include, in order.

    Returns:
        A list of legend handles.
    """
    names = legend_labels or {}
    return [
        S.marker_handle(
            MARKERS[c], COLORS[c], names.get(c, c), size=5, edge=_edge(COLORS[c])
        )
        for c in include
    ]


def _sized_labels():
    """Legend labels with the core-sample size of each chatbot group.

    Reads chatbot_sizes (dev, n).

    Returns:
        A dict of labels by chatbot of DEV_MAIN: "ChatGPT (n = 1017)", with no thousands
        separator (labels.count_style).
    """
    n = io.load(SECTION, "chatbot_sizes").set_index("dev").n
    return {c: f"{c} (n = {n[c]})" for c in DEV_MAIN}


def _starred(label, q):
    """A row label with " *" appended when its q is below 0.05.

    Args:
        label: The row label.
        q: The row's Benjamini-Hochberg q.

    Returns:
        The label, starred if significant.
    """
    return f"{label} *" if q < 0.05 else label


def _asked(table):
    """The number of respondents asked each row's question: its n plus its blank or invalid answers.

    Args:
        table: A results table with n_All and n_missing columns.

    Returns:
        A Series of counts, one per row.
    """
    return table["n_All"] + table["n_missing"].fillna(0)


def _panel_n(table):
    """The all-users n of the rows asked of everyone in the panel.

    A skipped question's row (asked of fewer respondents) is left out, as it shows its own n
    (_shares).

    Args:
        table: A results table with n_All and n_missing columns.

    Returns:
        A Series of n_All for those rows.
    """
    asked = _asked(table)
    return table.loc[asked == asked.max(), "n_All"]


def _shares(table, label, q, columns):
    """The wide dot-plot table of a panel, in percent.

    Rows run top to bottom with the shown label as index, starred by _starred; one column per series
    (DEV_MAIN, then the all-users series if any). A row asked of fewer respondents than the panel's others
    (a skipped question) shows its n in its label.

    Args:
        table: A results table with the label, q, share, n_All and n_missing columns.
        label: The column of row labels.
        q: The column of q values.
        columns: The share columns (proportions): those of DEV_MAIN, then the all-users one if any.

    Returns:
        A DataFrame of percentages indexed by label, with columns DEV_MAIN (and the all-users column).
    """
    out = table[columns] * 100
    out.columns = DEV_MAIN + list(columns[len(DEV_MAIN) :])
    asked = _asked(table)
    shown = [
        lab if a == asked.max() else f"{lab} (n = {k})"
        for lab, a, k in zip(table[label], asked, table["n_All"])
    ]
    out.index = [_starred(lab, v) for lab, v in zip(shown, table[q])]
    return out


def _dot_panel(
    ax,
    wide,
    all_col=None,
    xlim=(0, 100),
    xlabel="Share of users",
    step=20,
    wrap=60,
    n=None,
):
    """Dot plot: a marker per chatbot in each row and a tick for the all-users series.

    Args:
        ax: The matplotlib Axes to draw on.
        wide: A table from _shares.
        all_col: The all-users column, or None to draw no tick.
        xlim: The x-axis limits (percent).
        xlabel: The x-axis label.
        step: The spacing of the x-axis ticks.
        wrap: The width at which the row labels wrap.
        n: The all-users n of the rows asked of everyone (a Series, _panel_n), shown in the axis
            label as one number or, where a blank answer leaves some rows with fewer, as a range.

    Returns:
        The array of row positions.
    """
    offsets = np.linspace(-0.24, 0.24, len(DEV_MAIN))
    y = np.arange(len(wide))
    for c, dy in zip(DEV_MAIN, offsets):
        ax.scatter(
            wide[c],
            y + dy,
            s=20,
            marker=MARKERS[c],
            color=COLORS[c],
            edgecolors=_edge(COLORS[c]),
            linewidths=0.5,
            zorder=3,
            clip_on=False,
        )
    if all_col is not None:
        ax.scatter(
            wide[all_col], y, marker="|", s=120, color=S.INK, linewidths=1.1, zorder=2
        )
    ax.set_yticks(y, [S.wrap(lab, wrap) for lab in wide.index])
    ax.set_ylim(len(wide) - 0.5, -0.5)
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(step))
    S.percent_axis(ax)
    S.category_axis(ax)
    S.value_grid(ax)
    for yi in y[:-1]:
        ax.axhline(yi + 0.5, color="#F2F2F2", lw=0.5, zorder=0)
    if n is not None:
        n = f"{n.min()}" if n.nunique() == 1 else f"{n.min()}–{n.max()}"
    ax.set_xlabel(xlabel if n is None else f"{xlabel} (n = {n} overall)")
    return y


def _legend_bottom(fig, legend_labels, all_label):
    """Add the chatbot legend below the figure, with a tick entry for the all-users series.

    Args:
        fig: The matplotlib Figure.
        legend_labels: Labels by chatbot (None for the chatbot names).
        all_label: The label of the all-users tick, or a falsy value for none.
    """
    handles = _chatbot_handles(legend_labels)
    if all_label:
        handles.append(S.tick_handle(all_label))
    S.legend(fig, handles, loc="outside lower center", ncol=len(handles), frame=True)


def plot_adoption_funnel():
    """Line chart of the adoption funnel by chatbot, on a log scale.

    Reads adoption_funnel (dev, the STAGES columns and most_given_pastmo): a line per chatbot across the
    stages, labeled at its end, with the share of past-month users for whom it is the most-used chatbot
    printed at that stage.

    Returns:
        The matplotlib Figure.
    """
    f = io.load(SECTION, "adoption_funnel").set_index("dev")
    fig, ax = S.subplots(width="full", height=2.9)
    x = np.arange(1, len(STAGES) + 1)
    stages = [key for key, _ in STAGES]
    for c in ["Meta AI", "Grok", "Claude", "Gemini", "ChatGPT"]:
        values = f.loc[c, stages].astype(float) * 100
        color = COLORS[c] if c != "Meta AI" else "#9A9A9A"
        ls = "-" if c != "Meta AI" else (0, (2, 1.5))
        ax.plot(
            x,
            values,
            color=color,
            lw=1.5,
            ls=ls,
            zorder=3,
            marker=MARKERS[c],
            markersize=4.2,
            markeredgecolor=_edge(color),
            markeredgewidth=0.5,
        )
        ax.annotate(
            c,
            (x[-1], values.iloc[-1]),
            xytext=(6, NAME_NUDGE.get(c, 0)),
            textcoords="offset points",
            va="center",
            fontsize=S.SIZE["value"],
            color=S.text_color(color),
        )
        # share of past-month users for whom it is the most-used chatbot
        above = c in SHARE_ABOVE
        ax.annotate(
            f"{100 * f.loc[c, 'most_given_pastmo']:.0f}%",
            (x[3], values.iloc[3]),
            xytext=(6, 3) if above else (-5, -6),
            textcoords="offset points",
            ha="left" if above else "right",
            va="bottom" if above else "top",
            fontsize=S.SIZE["note"],
            color=S.text_color(color),
        )
    ax.set_yscale("log")
    ax.set_ylim(0.4, 130)
    ax.set_yticks([1, 3, 10, 30, 100], ["1%", "3%", "10%", "30%", "100%"])
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xticks(x, [S.wrap(lab, 16) for _, lab in STAGES])
    ax.set_xlim(0.7, 5.6)
    ax.tick_params(axis="x", length=0)
    S.value_grid(ax, "y")
    ax.set_ylabel("Share of respondents (log scale)")
    return fig


def plot_profile():
    """Dot plots of demographics and usage patterns by most-used chatbot.

    Reads profile_by_chatbot (measure, the share columns of DEV_MAIN and All, q, n_All, n_missing), one panel
    per entry of PROFILE_PANELS with the rows of PROFILE_ROWS.

    Returns:
        The matplotlib Figure.
    """
    p = io.load(SECTION, "profile_by_chatbot").set_index("measure")
    fig, axes = S.subplots(1, 2, width="full", height=2.55)
    for ax, (panel, title) in zip(axes, PROFILE_PANELS.items()):
        rows = [(m, lab) for pa, m, lab in PROFILE_ROWS if pa == panel]
        d = p.loc[[m for m, _ in rows]].assign(label=[lab for _, lab in rows])
        wide = _shares(d, "label", "q", DEV_MAIN + ["All"])
        _dot_panel(ax, wide, all_col="All", xlim=(0, 80), n=_panel_n(d))
        S.panel_title(ax, title)
    _legend_bottom(fig, _sized_labels(), "All users")
    return fig


def plot_use_cases():
    """Personal-use domains and open-ended most important uses, by most-used chatbot.

    Panel (a) reads use_cases_by_chatbot (domain, share_<chatbot>, share_All, q, n_All, n_missing),
    sorted by the all-users share; panel (b) reads themes_by_chatbot (_themes_panel).

    Returns:
        The matplotlib Figure.
    """
    domains = io.load(
        SECTION, "use_cases_by_chatbot", relabel={"domain": labels.category}
    )
    domains = domains.sort_values("share_All", ascending=False)
    fig, axes = S.subplots(1, 2, width="full", height=3.9)
    ax_a = axes[0]
    wide = _shares(domains, "domain", "q", [f"share_{g}" for g in DEV_MAIN + ["All"]])
    _dot_panel(
        ax_a,
        wide,
        all_col="share_All",
        xlim=(0, 80),
        step=40,
        wrap=26,
        n=_panel_n(domains),
    )
    S.panel_title(ax_a, "(a) Personal-use domains")
    _themes_panel(axes[1], io.load(SECTION, "themes_by_chatbot"))
    _legend_bottom(fig, _sized_labels(), "All users (panel a)")
    return fig


def _themes_panel(ax, themes):
    """Dot plot of the open-ended themes by chatbot; each group heading takes a row of its own.

    The rows are THEME_ROWS under the headings of THEME_GROUPS, starred by q; a note gives each
    chatbot's number of responses per field.

    Args:
        ax: The matplotlib Axes to draw on.
        themes: The themes_by_chatbot table (field, theme, dev, share, q, denom).
    """
    ypos, ticks, heads = {}, [], []
    y = 0
    for field, group in THEME_GROUPS.items():
        heads.append((y, group))
        ticks.append("")
        y += 1
        for f, theme, label in THEME_ROWS:
            if f != field:
                continue
            q = themes[(themes.field == field) & (themes.theme == theme)].q.iloc[0]
            ypos[(field, theme)] = y
            ticks.append(S.wrap(_starred(label, q), 26))
            y += 1
    for c, dy in zip(DEV_MAIN, np.linspace(-0.24, 0.24, len(DEV_MAIN))):
        s = themes[themes.dev == c].set_index(["field", "theme"]).loc[list(ypos)]
        ax.scatter(
            s.share * 100,
            [ypos[key] + dy for key in ypos],
            s=20,
            marker=MARKERS[c],
            color=COLORS[c],
            edgecolors=_edge(COLORS[c]),
            linewidths=0.5,
            zorder=3,
            clip_on=False,
        )
    ax.set_yticks(range(y), ticks)
    for yy, group in heads:
        ax.text(
            -0.02,
            yy,
            group,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=S.SIZE["tick"] - 0.5,
            fontstyle="italic",
            color=S.INK_2,
        )
        if yy > 0:
            ax.axhline(yy - 0.5, color=S.GRAY, lw=0.6)
    ax.set_ylim(y - 0.5, -0.5)
    ax.set_xlim(0, 80)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(40))
    S.percent_axis(ax)
    S.category_axis(ax)
    S.value_grid(ax)
    ax.set_xlabel("Share of responses")
    S.panel_title(ax, "(b) Most important use (open-ended)")
    n = {
        field: themes[themes.field == field]
        .drop_duplicates("dev")
        .set_index("dev")
        .denom
        for field in THEME_GROUPS
    }
    note = (
        "n outside work: "
        + ", ".join(f"{c} {n['personal_text'][c]}" for c in DEV_MAIN)
        + ";\nat work: "
        + ", ".join(str(n["work_text"][c]) for c in DEV_MAIN)
    )
    S.axis_note(ax, note, lines=2)


def plot_benefits():
    """Two panels on the benefits outcomes: R² contributions by block and subgroup means of the index.

    Panel (a) reads benefits_shapley_r2 (block, outcome, shapley): one bar panel per block of the
    Shapley-Owen contribution to R². Panel (b) reads benefits_subgroup_means (grouping, level, mean) and
    benefits_subgroup_ranges (grouping, min/max level and mean, range_sd): the mean benefits index of
    each level, with the range of each grouping and its lowest and highest levels labeled.

    Returns:
        The matplotlib Figure.
    """
    shapley = io.load(SECTION, "benefits_shapley_r2")
    means = io.load(SECTION, "benefits_subgroup_means")
    ranges = io.load(SECTION, "benefits_subgroup_ranges").set_index("grouping")
    fig = S.figure(width="full", height=4.6)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.05], hspace=0.06)

    blocks = list(dict.fromkeys(shapley.block))
    outcomes = list(dict.fromkeys(shapley.outcome))
    axes = top.subplots(1, len(blocks), sharey=True)
    for ax, block in zip(axes, blocks):
        values = (
            shapley[shapley.block == block]
            .set_index("outcome")
            .loc[outcomes, "shapley"]
            * 100
        )
        color = S.BLUE if block == "Chatbot" else "#BCD6E7"
        y = np.arange(len(values))
        ax.barh(y, values, height=0.62, color=color, zorder=2)
        for yi, v in zip(y, values):
            ax.annotate(
                f"{v:.1f}",
                (v, yi),
                xytext=(2.5, 0),
                textcoords="offset points",
                va="center",
                fontsize=S.SIZE["value"],
                color=S.BLUE if block == "Chatbot" else S.INK_2,
            )
        ax.set_xlim(0, 27)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
        S.percent_axis(ax)
        S.value_grid(ax)
        S.category_axis(ax)
        ax.set_title(
            block, loc="center", fontsize=S.SIZE["tick"], fontweight="normal", pad=3
        )
    axes[0].set_yticks(range(len(outcomes)), outcomes)
    axes[0].set_ylim(len(outcomes) - 0.5, -0.5)
    top.supxlabel("Contribution to R² (percentage points)", fontsize=S.SIZE["axis"])
    top.suptitle(
        S.panel_letter("(a) Contribution of each block to R² (Shapley–Owen)"),
        x=0.0,
        ha="left",
        fontsize=S.SIZE["panel"],
        fontweight="bold",
    )

    ax = bottom.subplots()
    groupings = list(dict.fromkeys(means.grouping))
    for y, g in enumerate(groupings):
        d = means[means.grouping == g]
        r = ranges.loc[g]
        ax.plot(
            [r.min_mean, r.max_mean],
            [y, y],
            color="#E3E3E3",
            lw=5,
            solid_capstyle="butt",
            zorder=1,
        )
        if g == "Chatbot":
            for row in d.itertuples():
                c = row.level
                ax.scatter(
                    row.mean,
                    y,
                    marker=MARKERS[c],
                    s=24,
                    color=COLORS[c],
                    edgecolors=_edge(COLORS[c]),
                    linewidths=0.5,
                    zorder=3,
                )
        else:
            ax.scatter(d["mean"], [y] * len(d), s=14, color=S.INK_2, zorder=3)
            for level, value, is_min in (
                (r.min_level, r.min_mean, True),
                (r.max_level, r.max_mean, False),
            ):
                ax.annotate(
                    level,
                    (value, y),
                    xytext=(-1 if is_min else 1, 3),
                    textcoords="offset points",
                    ha="right" if is_min else "left",
                    va="bottom",
                    fontsize=S.SIZE["note"],
                    color=S.INK_2,
                )
        ax.text(
            1.01,
            y,
            f"range {r.range_sd:.2f} SD",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=S.SIZE["note"],
            color=S.INK_2,
        )
    ax.axvline(0, color=S.INK, lw=0.7)
    ax.set_yticks(range(len(groupings)), groupings)
    ax.set_ylim(len(groupings) - 0.5, -0.8)
    ax.set_xlim(-0.8, 0.6)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace("-", "−"))
    )
    S.category_axis(ax)
    S.value_grid(ax)
    ax.set_xlabel("Mean benefits index (SD from sample mean)")
    S.panel_title(ax, "(b) Benefits index by subgroup")
    S.legend(
        bottom, _chatbot_handles(_sized_labels()), loc="outside lower center", ncol=4
    )
    return fig


def plot_effects():
    """Dot plots of the positive and negative effects reported, by most-used chatbot.

    Reads effects_by_chatbot (item, kind, the share columns of DEV_MAIN and All, q, n_All, n_missing), one
    panel per entry of EFFECT_PANELS, rows sorted by the all-users share.

    Returns:
        The matplotlib Figure.
    """
    e = io.load(SECTION, "effects_by_chatbot")
    e["label"] = e["item"].map(EFFECT_LABELS).map(labels.effect)
    fig, axes = S.subplots(
        2, 1, width="full", height=6.0, gridspec_kw={"height_ratios": [8, 11]}
    )
    for ax, (kind, title) in zip(axes, EFFECT_PANELS.items()):
        d = e[e.kind == kind].sort_values("All", ascending=False)
        _dot_panel(
            ax,
            _shares(d, "label", "q", DEV_MAIN + ["All"]),
            all_col="All",
            n=_panel_n(d),
        )
        S.panel_title(ax, title)
    _legend_bottom(fig, _sized_labels(), "All users")
    return fig


def plot_successive_controls():
    """Gemini and Claude estimates (vs ChatGPT) as controls are added, one panel per outcome.

    Reads benefits_successive_controls (outcome, dev, spec, estimate, ci_lo, ci_hi): for each panel of
    SUCCESSIVE_PANELS, the estimate and 95% interval under each specification of SPECIFICATIONS.

    Returns:
        The matplotlib Figure.
    """
    suc = io.load(SECTION, "benefits_successive_controls")
    fig, axes = S.subplots(
        1, len(SUCCESSIVE_PANELS), width="full", height=2.2, sharey=True
    )
    for ax, (outcome, title, xlabel, null, scale) in zip(axes, SUCCESSIVE_PANELS):
        for c, dy in (("Gemini", -0.13), ("Claude", 0.13)):
            s = suc[(suc.outcome == outcome) & (suc.dev == c)].sort_values("spec")
            ax.hlines(
                s.spec + dy,
                s.ci_lo,
                s.ci_hi,
                lw=1.0,
                zorder=2,
                color=S.text_color(COLORS[c]) if c == "Gemini" else COLORS[c],
            )
            ax.scatter(
                s.estimate,
                s.spec + dy,
                marker=MARKERS[c],
                s=20,
                color=COLORS[c],
                edgecolors=_edge(COLORS[c]),
                linewidths=0.5,
                zorder=3,
            )
        ax.axvline(null, color=S.INK, lw=0.7)
        if scale == "log":
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 3, 4], ["1", "2", "3", "4"])
            ax.xaxis.set_minor_locator(mticker.NullLocator())
        else:
            ax.xaxis.set_major_formatter(
                mticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace("-", "−"))
            )
        S.value_grid(ax)
        S.category_axis(ax)
        ax.set_xlabel(xlabel)
        S.panel_title(ax, title)
    axes[0].set_yticks(list(SPECIFICATIONS), list(SPECIFICATIONS.values()))
    axes[0].set_ylim(max(SPECIFICATIONS) + 0.5, -0.5)
    S.legend(
        fig,
        _chatbot_handles(include=["Gemini", "Claude"]),
        loc="outside lower center",
        ncol=2,
    )
    return fig


def plot_homing():
    """Dot plots of the reasons for using one chatbot and for using two, by most-used chatbot.

    Reads homing_reasons (reason, the share columns of DEV_MAIN and All, q, n_<chatbot>), one panel per entry
    of REASON_PANELS; a note gives each chatbot's n. Panel (a) shows the reasons in REASON_LABELS
    only: r1_unique (supports uses other chatbots cannot) and r1_work_req (required for work)
    are in homing_reasons.csv but not drawn; their tests still enter the BH correction.

    Returns:
        The matplotlib Figure.
    """
    reasons = io.load(SECTION, "homing_reasons").set_index("reason")
    fig, axes = S.subplots(1, 2, width="full", height=3.2)
    for ax, (prefix, title) in zip(axes, REASON_PANELS.items()):
        keys = [k for k in REASON_LABELS if k.startswith(prefix)]
        d = reasons.loc[keys].assign(label=[REASON_LABELS[k] for k in keys])
        _dot_panel(
            ax,
            _shares(d, "label", "q", DEV_MAIN + ["All"]),
            all_col="All",
            xlim=(0, 80),
            xlabel="Share of respondents",
        )
        S.panel_title(ax, title)
        first = d.iloc[0]  # everyone in the panel was asked every reason
        S.axis_note(ax, "n: " + ", ".join(f"{c} {first[f'n_{c}']}" for c in DEV_MAIN))
    _legend_bottom(fig, None, "All respondents in panel")
    return fig


FIGURES = [
    ("fig14_dev_adoption", plot_adoption_funnel),
    ("fig15_dev_profile", plot_profile),
    ("fig16_dev_usecases", plot_use_cases),
    ("fig17_dev_benefits", plot_benefits),
    ("fig31_dev_effects", plot_effects),
    ("fig32_dev_successive", plot_successive_controls),
    ("fig33_dev_homing", plot_homing),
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
