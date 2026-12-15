"""EMH use: figures.

Emotional and mental health (EMH) use: who uses chatbots for EMH, what they did before, and who
reports each EMH-related positive and negative effect.

Every number comes from outputs/results/mental_health/, written by
aibenefits/analysis/mental_health/run_mental_health.py. Figures go to outputs/figures/; the
tables are written by latex_tables/mental_health.py.

Run, from the repo root, after run_mental_health.py:
    uv run python -m aibenefits.report.figures.mental_health [STEM ...]
"""

from collections import namedtuple

import matplotlib as mpl
import matplotlib.ticker as mticker
import numpy as np

from aibenefits.analysis.mental_health.data import (
    EMH_BENEFIT_COLS,
    EMH_COLS,
    EMH_DOMAIN,
    EMH_USE_COL,
)
from aibenefits.analysis.utils.recode import DOMAIN_KEYS, DOMAIN_LABELS, wording
from aibenefits.report.utils import io, labels
from aibenefits.report.utils import style as S
from aibenefits.sample.codebook import SUBSTITUTES_LABELS

SECTION = "mental_health"
STAR_KEY = "* q < 0.05, ** q < 0.01, *** q < 0.001 (BH-adjusted)"
# Levels drawn in the predictor figures: the covariate's joint test q < ALPHA and the
# level's own nominal p < ALPHA
ALPHA = 0.05
SHOWN_KEY = "Levels shown: covariate q < 0.05 and level nominal p < 0.05"
PANEL_TITLES = {
    "demographics": "(a) Demographic characteristics",
    "usage": "(b) Usage patterns",
}
# The household activity categories other than EMH, which enter the models as one block
CATEGORIES_LABEL = "Household activity categories other than EMH"
# Covariate names: the shared ones (labels.COVARIATES), EMH use and the categories block
VARIABLE_LABELS = {
    **labels.COVARIATES,
    EMH_USE_COL: "Uses chatbots for EMH",
    "categories": CATEGORIES_LABEL,
}
# One marker per outcome in the positive/negative effect predictors plot, in legend order
OUTCOME_MARKERS = {
    "benefit_less_anxiety": "o",
    "benefit_less_isolated": "s",
    "benefit_more_control": "D",
    "harm_dependent": "^",
    "harm_felt_worse": "v",
}
# Vertical spacing between outcomes within a row of the positive/negative effect predictors plot
ROW_DODGE = 0.15
COMBINATION_LABELS = {
    "benefit_only": "Positive effect only",
    "both": "Both",
    "harm_only": "Negative effect only",
    "neither": "Neither",
}
# Short labels for substitute options (options not listed are shown as is)
OPTION_LABELS = {
    SUBSTITUTES_LABELS[2]: "Asking for unpaid help",
    SUBSTITUTES_LABELS[4]: "Using free resources",
    SUBSTITUTES_LABELS[5]: "Doing it entirely on my own",
    SUBSTITUTES_LABELS[6]: "Did not do this without chatbots",
}
# Substitute options in the column order of the EMH vs. other domain figure and table:
# on my own, unpaid help, a professional, free resources, a paid product, did not do this
SUBSTITUTE_ORDER = [SUBSTITUTES_LABELS[n] for n in [5, 2, 1, 4, 3, 6]]
# Non-EMH personal-use domains (their utils.recode.DOMAIN_KEYS), in the row order of
# the EMH vs. other domain figure and table: the DOMAIN_LABELS, three of them shortened
SHORT = {
    "administrative": "Administrative tasks",
    "hobbies": "Projects and hobbies",
    "household": "Household activities",
}
SHORT_DOMAIN_LABELS = {
    key: SHORT.get(key, DOMAIN_LABELS[key])
    for key in DOMAIN_KEYS.values()
    if key != EMH_DOMAIN
}


# ------------------------------------------------------------- formatting helpers
def _signed(v, decimals=1):
    """A signed number with a typographic minus: "+6.0" / "−5.6".

    Args:
        v: The number.
        decimals: The number of decimals.

    Returns:
        The formatted string.
    """
    return f"{v:+.{decimals}f}".replace("-", "−")


def _pp(v, _=None):
    """Tick formatter for a percentage-point axis: "0" at zero, signed integers otherwise.

    Args:
        v: The tick value.
        _: The tick position (unused; matplotlib's FuncFormatter passes it).

    Returns:
        The tick label.
    """
    return "0" if abs(v) < 1e-9 else _signed(v, 0)


def _pp_axis(ax, lo, hi, step=10):
    """Style a horizontal percentage-point difference axis with a zero line.

    Args:
        ax: The matplotlib Axes.
        lo: The lower x limit.
        hi: The upper x limit.
        step: The spacing of the x-axis ticks.
    """
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(step))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_pp))
    ax.axvline(0, color=S.INK, lw=0.7, zorder=1)
    S.value_grid(ax)
    S.category_axis(ax)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Difference from reference (pp)")


def _level_text(variable, level):
    """Display label for a covariate level in a figure (labels.level, its $ signs escaped).

    Args:
        variable: The covariate.
        level: The level, as stored in the results ("use_<key>" for a category).

    Returns:
        The label, safe for matplotlib's math parsing.
    """
    if variable == "categories" and str(level).startswith("use_"):
        return labels.category(SHORT_DOMAIN_LABELS[level.removeprefix("use_")])
    return labels.level(variable, level).replace("$", r"\$")


# One tick row of a predictor figure: a covariate header (key None) or a level with data
Row = namedtuple("Row", "label bold key")


def _grouped_rows(levels, stars=True):
    """Tick rows grouping each covariate's levels under a bold header.

    A covariate with several levels gets a header "Variable (ref. Reference) ***" and one
    indented row per level; a binary covariate gets a single bold row "Variable: Yes
    (ref. No) ***" that carries its data.

    Args:
        levels: Distinct (variable, level) rows, in drawing order, with ref_level and q_joint.
        stars: Append the covariate's q stars to its header.

    Returns:
        A list of Row; key is (variable, level) for rows with data, None for headers.
    """
    rows = []
    for variable, lv in levels.groupby("variable", sort=False):
        first = lv.iloc[0]
        sig = f" {S.stars(first.q_joint)}" if stars and S.stars(first.q_joint) else ""
        name, ref = VARIABLE_LABELS[variable], _level_text(variable, first.ref_level)
        if len(lv) == 1 and ref == "No":
            label = S.wrap(
                f"{name}: {_level_text(variable, first.level)} (ref. No)", 36
            )
            rows.append(Row(f"{label}{sig}", True, (variable, first.level)))
            continue
        rows.append(Row(f"{S.wrap(f'{name} (ref. {ref})', 36)}{sig}", True, None))
        rows += [
            Row(f"    {_level_text(variable, r.level)}", False, (variable, r.level))
            for r in lv.itertuples()
        ]
    return rows


def _grouped_axis(ax, rows, n_rows):
    """Draw left-aligned tick labels from `rows`: bold headers, indented levels, a line between covariates.

    The axis spans `n_rows` rows, so panels with fewer rows keep the same row height, top-aligned.
    Call after the axis styling, which resets the tick padding.

    Args:
        ax: The matplotlib Axes.
        rows: The tick rows, from _grouped_rows.
        n_rows: The number of rows the axis spans.
    """
    ax.set_yticks(np.arange(len(rows)), [r.label for r in rows])
    ax.set_ylim(n_rows - 0.5, -0.5)
    ticks = ax.get_yticklabels()
    for tick, row in zip(ticks, rows):
        tick.set_fontweight("bold" if row.bold else "normal")
    for i, row in enumerate(rows):
        if row.bold and i > 0:
            ax.axhline(i - 0.5, color="#D9D9D9", lw=0.6, zorder=0)
    renderer = ax.figure.canvas.get_renderer()
    width = max(t.get_window_extent(renderer).width for t in ticks) * 72 / ax.figure.dpi
    for tick in ticks:
        tick.set_horizontalalignment("left")
    ax.tick_params(axis="y", pad=width + 4)


def _is_benefit(col):
    """Whether an EMH effect column is a benefit (positive effect).

    Args:
        col: An EMH effect column name.

    Returns:
        True if it starts with "benefit_".
    """
    return col.startswith("benefit_")


def _effect_color(col):
    """The color of an EMH effect: blue for a benefit, purple for a harm.

    Args:
        col: An EMH effect column name.

    Returns:
        The color.
    """
    return S.BLUE if _is_benefit(col) else S.PURPLE


def effect_name(col):
    """Standard name of an EMH effect column, e.g. "Reduced anxiety or stress".

    Args:
        col: An EMH effect column name.

    Returns:
        The display name.
    """
    return labels.effect(wording(col))


def option_name(option):
    """Standard name of a substitute option (survey wording).

    Args:
        option: A substitute option as the results CSVs write it (its key or its label).

    Returns:
        The display name.
    """
    return labels.alternative(OPTION_LABELS.get(option, option))


def _level_rows(d):
    """The distinct (variable, level) rows of a significant-level table, in order.

    Args:
        d: A significant-level table (variable, level, ...).

    Returns:
        The DataFrame of the first row of each (variable, level), with a fresh index.
    """
    return d.drop_duplicates(["variable", "level"]).reset_index(drop=True)


def _nominal_significant(d):
    """The rows of a significant-level table whose own nominal p is also below ALPHA.

    Args:
        d: A significant-level table with a p column.

    Returns:
        The DataFrame of those rows, with a fresh index.
    """
    return d[d.p < ALPHA].reset_index(drop=True)


# ----------------------------------------------------------------- figures
def plot_emh_predictors():
    """Lollipop plot of the EMH-use rate difference from the reference level, by covariate level.

    Reads emh_predictors/significant_level_diffs (group, variable, level, ref_level, diff_pp, p,
    q_joint): the levels whose covariate's joint test is significant (q, stars on the covariate) and
    whose own nominal p is too, one panel per group of PANEL_TITLES.

    Returns:
        The matplotlib Figure.
    """
    d = _nominal_significant(
        io.load(
            SECTION,
            "emh_predictors/significant_level_diffs",
            dtype={"level": str, "ref_level": str},
        )
    )
    groups = [g for g in PANEL_TITLES if g in set(d.group)]
    rows = {g: _grouped_rows(_level_rows(d[d.group == g])) for g in groups}
    max_rows = max(len(r) for r in rows.values())
    # Room on the right for the largest difference and its value label
    hi = max(36, 10 * np.ceil((d.diff_pp.max() + 8) / 10))
    fig, axes = S.subplots(
        1, len(groups), width="full", height=0.9 + 0.3 * max_rows, squeeze=False
    )
    for ax, g in zip(axes[0], groups):
        sub = d[d.group == g]
        row_of = {row.key: i for i, row in enumerate(rows[g]) if row.key}
        y = np.array([row_of[(r.variable, r.level)] for r in sub.itertuples()])
        colors = [S.BLUE if v > 0 else S.PURPLE for v in sub.diff_pp]
        ax.hlines(y, 0, sub.diff_pp, colors=colors, lw=1.5, zorder=2)
        ax.scatter(
            sub.diff_pp,
            y,
            s=30,
            color=colors,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
        )
        for yi, v, c in zip(y, sub.diff_pp, colors):
            ax.annotate(
                _signed(v),
                (v, yi),
                xytext=(6 if v > 0 else -6, 0),
                textcoords="offset points",
                ha="left" if v > 0 else "right",
                va="center",
                fontsize=S.SIZE["value"],
                color=c,
            )
        _pp_axis(ax, -29, hi, step=20)
        _grouped_axis(ax, rows[g], max_rows)
        S.panel_title(ax, PANEL_TITLES[g])
    fig.text(
        0.5,
        0,
        f"{STAR_KEY}\n{SHOWN_KEY}",
        ha="center",
        va="top",
        fontsize=S.SIZE["note"],
        color=S.INK_3,
    )
    return fig


def plot_substitute_pairs():
    """Heatmap of pairwise comparisons of what EMH users did before chatbots (upper triangle).

    Reads substitutes/pairwise_diffs (row_option, col_option, row_n, diff_pp, q); cells with q < 0.05
    are outlined.

    Returns:
        The matplotlib Figure.
    """
    d = io.load(SECTION, "substitutes/pairwise_diffs")
    rows = list(dict.fromkeys(d.row_option))
    cols = list(dict.fromkeys(d.col_option))
    n = d.drop_duplicates("row_option").set_index("row_option").row_n
    vals = np.full((len(rows), len(cols)), np.nan)
    text = [[""] * len(cols) for _ in rows]
    outline = [[False] * len(cols) for _ in rows]
    for r in d.itertuples():
        i, j = rows.index(r.row_option), cols.index(r.col_option)
        vals[i, j] = r.diff_pp
        text[i][j] = f"{_signed(r.diff_pp)} pp{S.stars(r.q)}"
        outline[i][j] = bool(r.q < ALPHA)
    fig, ax = S.subplots(width="full", height=2.6)
    S.heatmap(
        ax,
        vals,
        [f"{option_name(r)} (n = {n[r]})" for r in rows],
        [S.wrap(option_name(c), 18) for c in cols],
        S.sequential_cmap(S.BLUES[:9]),
        0,
        45,
        text=text,
        outline=outline,
    )
    ax.xaxis.tick_top()
    return fig


def plot_substitutes_vs_domains():
    """Heatmap of what EMH users did before chatbots for EMH vs. for each other category they use.

    Reads substitutes/paired_emh_vs_other (domain, option, n, diff_pp, q): rows are the domains of
    SHORT_DOMAIN_LABELS, columns the options of SUBSTITUTE_ORDER; cells with q < 0.05 are outlined and
    bold.

    Returns:
        The matplotlib Figure.
    """
    d = io.load(SECTION, "substitutes/paired_emh_vs_other")
    rows, cols = list(SHORT_DOMAIN_LABELS), SUBSTITUTE_ORDER
    n = d.drop_duplicates("domain").set_index("domain").n
    m = d.set_index(["domain", "option"])
    vals = np.array([[m.loc[(r, c), "diff_pp"] for c in cols] for r in rows])
    q = [[m.loc[(r, c), "q"] for c in cols] for r in rows]
    sig = [[v < ALPHA for v in row] for row in q]
    text = [
        [f"{_signed(vals[i, j])} pp{S.stars(q[i][j])}" for j in range(len(cols))]
        for i in range(len(rows))
    ]
    fig = S.figure(width="full", height=3.9)
    ax = fig.add_subplot()
    cmap = S.diverging_cmap()
    norm = S.heatmap(
        ax,
        vals,
        [f"{labels.category(SHORT_DOMAIN_LABELS[r])} (n = {n[r]})" for r in rows],
        [S.wrap(option_name(c), 11) for c in cols],
        cmap,
        -25,
        25,
        text=text,
        outline=sig,
        bold=sig,
    )
    ax.xaxis.tick_top()
    ax.set_ylabel("Use domain")
    ax.set_xlabel("Substitute option", labelpad=6)
    ax.xaxis.set_label_position("top")
    cb = S.colorbar(
        fig,
        ax,
        cmap,
        norm,
        orientation="horizontal",
        location="bottom",
        fraction=0.035,
        pad=0.02,
        aspect=50,
        ticks=[-25, 0, 25],
    )
    cb.ax.set_xticklabels(["Less often for EMH", "0", "More often for EMH"])
    cb.set_label(
        "EMH minus the row use domain (percentage points)",
        fontsize=S.SIZE["note"] + 0.5,
    )
    return fig


def plot_benefit_harm_predictors():
    """Dot plot of each EMH effect's rate difference from the reference level, by covariate level.

    Reads benefit_harm_predictors/significant_level_diffs (group, variable, level, ref_level,
    emh_outcome, diff_pp, p, q_joint): the outcome x level pairs whose covariate's joint test is
    significant (q, stars on each marker) and whose own nominal p is too, one marker per outcome of
    OUTCOME_MARKERS, dodged within each row.

    Returns:
        The matplotlib Figure.
    """
    d = _nominal_significant(
        io.load(
            SECTION,
            "benefit_harm_predictors/significant_level_diffs",
            dtype={"level": str, "ref_level": str},
        )
    )
    outcomes = list(OUTCOME_MARKERS)
    groups = [g for g in PANEL_TITLES if g in set(d.group)]
    rows = {g: _grouped_rows(_level_rows(d[d.group == g]), stars=False) for g in groups}
    max_rows = max(len(r) for r in rows.values())
    fig, axes = S.subplots(
        1, len(groups), width="full", height=1.3 + 0.36 * max_rows, squeeze=False
    )
    for ax, g in zip(axes[0], groups):
        row_of = {row.key: i for i, row in enumerate(rows[g]) if row.key}
        sub = d[d.group == g].copy()
        sub["order"] = sub.emh_outcome.map(outcomes.index)
        sub = sub.sort_values(["variable", "level", "order"], kind="stable")
        # Dodge only the outcomes drawn in each row, centered on the row
        sub["k"] = sub.groupby(["variable", "level"]).cumcount()
        sub["n"] = sub.groupby(["variable", "level"]).emh_outcome.transform("size")
        for r in sub.itertuples():
            c = _effect_color(r.emh_outcome)
            y = row_of[(r.variable, r.level)] + (r.k - (r.n - 1) / 2) * ROW_DODGE
            ax.scatter(
                r.diff_pp,
                y,
                marker=OUTCOME_MARKERS[r.emh_outcome],
                s=26,
                color=c,
                edgecolors="white",
                linewidths=0.5,
                zorder=3,
            )
            ax.annotate(
                S.stars(r.q_joint),
                (r.diff_pp, y),
                xytext=(5, -1),
                textcoords="offset points",
                va="center",
                fontsize=S.SIZE["note"],
                color=c,
            )
        _pp_axis(ax, -15, 52)
        _grouped_axis(ax, rows[g], max_rows)
        S.panel_title(ax, PANEL_TITLES[g])
    present = set(d.emh_outcome)
    # Positive effects in the left column; negative effects and the keys in the right
    columns = {True: [], False: []}
    for col, marker in OUTCOME_MARKERS.items():
        if col in present:
            columns[_is_benefit(col)].append(
                S.marker_handle(
                    marker,
                    _effect_color(col),
                    labels.effect(
                        f"{'Benefit' if _is_benefit(col) else 'Harm'}: {wording(col)}"
                    ),
                    edge="white",
                )
            )
    left = columns[True]
    right = columns[False] + [
        mpl.lines.Line2D([], [], linestyle="", label=key)
        for key in (STAR_KEY, SHOWN_KEY)
    ]
    # Pad the shorter column so the column-major fill splits them as above
    n_legend_rows = max(len(left), len(right))
    blank = [
        mpl.lines.Line2D([], [], linestyle="", label="") for _ in range(n_legend_rows)
    ]
    handles = left + blank[len(left) :] + right + blank[len(right) :]
    S.legend(fig, handles, loc="outside lower center", ncol=2)
    return fig


# A sample of the frequency figures: its label, frequency table (one row per effect of
# EMH_COLS) and combination table (one row per combination of COMBINATION_LABELS)
Sample = namedtuple("Sample", "label items combo")
# The samples of the frequency figures: results-file suffix and label (as in mid-sentence)
SAMPLES = {"": "core sample", "_emh_users": "EMH users"}
# The light tint of an effect color, for the EMH users' bars
TINT = {S.BLUE: S.LIGHT_BLUE, S.PURPLE: S.LAVENDER}
# The fill of each combination in the stacked bar
COMBINATION_FILLS = {
    "benefit_only": dict(color=S.BLUE),
    "both": dict(color=S.BLUE, hatch="////", edgecolor=S.PURPLE),
    "harm_only": dict(color=S.PURPLE),
    "neither": dict(color="#DADADA"),
}
# The smallest combination share labeled inside its segment
MIN_SEGMENT_LABEL = 0.06


def _load_sample(suffix):
    """A sample's EMH effect frequencies and combinations.

    Reads benefit_harm_coupling/frequency<suffix> (share, count, n per effect of EMH_COLS) and
    benefit_harm_coupling/combination<suffix> (share, left_share, count, n per combination of
    COMBINATION_LABELS).

    Args:
        suffix: The results-file suffix of the sample (a key of SAMPLES).

    Returns:
        The Sample.
    """
    items = io.load(
        SECTION, f"benefit_harm_coupling/frequency{suffix}", index_col=0
    ).loc[EMH_COLS]
    combo = io.load(SECTION, f"benefit_harm_coupling/combination{suffix}", index_col=0)
    return Sample(SAMPLES[suffix], items, combo.loc[list(COMBINATION_LABELS)])


def _frequency_panel(ax, samples):
    """Horizontal bars of the share reporting each EMH effect, one bar per sample in each row.

    The core sample's bars are in the effect color, the EMH users' in its light tint (TINT).
    Each bar is labeled with its share and count.

    Args:
        ax: The matplotlib Axes.
        samples: The Samples (SAMPLES order), top to bottom within each row.
    """
    effects = list(samples[0].items.index)
    y = np.arange(len(effects))
    height = 0.8 / len(samples)
    for i, sample in enumerate(samples):
        offset = (i - (len(samples) - 1) / 2) * height
        colors = [
            _effect_color(col) if i == 0 else TINT[_effect_color(col)]
            for col in effects
        ]
        ax.barh(
            y + offset, sample.items.share * 100, color=colors, height=height, zorder=2
        )
        for yi, (_, r), color in zip(y, sample.items.iterrows(), colors):
            ax.annotate(
                f"{r.share * 100:.1f}% ({r['count']:.0f})",
                (r.share * 100, yi + offset),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=S.SIZE["value"],
                color=S.text_color(color),
            )
    ax.set_yticks(y, [effect_name(col) for col in effects])
    ax.set_ylim(len(effects) - 0.5, -0.5)
    S.category_axis(ax, "y")
    S.value_grid(ax, "x")
    # Room for the longest bar's label (about 14 pp), to the next 5%
    top = max(sample.items.share.max() for sample in samples) * 100
    ax.set_xlim(0, 5 * np.ceil((top + 14) / 5))
    ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
    S.percent_axis(ax)


def _combination_panel(bx, samples):
    """Stacked bars of the combinations of EMH positive and negative effects, one per sample.

    Each bar is labeled with its sample and n, and each segment at least MIN_SEGMENT_LABEL
    wide with its share. Sets matplotlib's hatch color and width for the "both" segment.

    Args:
        bx: The matplotlib Axes.
        samples: The Samples, top to bottom.

    Returns:
        The legend handles, one per combination.
    """
    for yi, sample in enumerate(samples):
        for key, r in sample.combo.iterrows():
            kw = dict(COMBINATION_FILLS[key])
            edge = kw.pop("edgecolor", "white")
            bx.barh(
                yi,
                r.share * 100,
                left=r.left_share * 100,
                height=0.7,
                linewidth=0.6 if key != "both" else 0.0,
                edgecolor=edge,
                **kw,
            )
            if r.share >= MIN_SEGMENT_LABEL:
                bx.text(
                    (r.left_share + r.share / 2) * 100,
                    yi,
                    f"{r.share * 100:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=S.SIZE["value"],
                    color=S.ink_on(kw["color"]),
                    bbox=dict(facecolor=kw["color"], edgecolor="none", pad=0.6)
                    if "hatch" in kw
                    else None,
                )
    handles = [
        mpl.patches.Patch(
            facecolor=kw["color"],
            hatch=kw.get("hatch"),
            edgecolor=kw.get("edgecolor", "none"),
            linewidth=0,
            label=COMBINATION_LABELS[key],
        )
        for key, kw in COMBINATION_FILLS.items()
    ]
    mpl.rcParams["hatch.color"] = S.PURPLE
    mpl.rcParams["hatch.linewidth"] = 0.6
    bx.set_xlim(0, 100)
    bx.set_ylim(len(samples) - 0.5, -0.5)
    bx.set_yticks(
        range(len(samples)),
        [
            f"{s.label[0].upper()}{s.label[1:]} (n = {s.combo.n.iloc[0]:,})"
            for s in samples
        ],
    )
    S.category_axis(bx, "y")
    bx.xaxis.set_major_locator(mticker.MultipleLocator(20))
    S.percent_axis(bx)
    return handles


def plot_benefit_harm_frequency():
    """Bar charts of the share reporting each EMH effect, and of the combinations of positive and negative.

    The core sample and the EMH users in it, side by side (_load_sample of each of SAMPLES):
    each effect has one bar per sample, the EMH users' in the light tint of the effect color,
    and the combinations have one stacked bar per sample.

    Returns:
        The matplotlib Figure.
    """
    samples = [_load_sample(suffix) for suffix in SAMPLES]
    fig = S.figure(width="full", height=4.3)
    ax, bx = fig.subplots(2, 1, height_ratios=[5, 1.6])
    _frequency_panel(ax, samples)
    ax.set_xlabel("Share of respondents with a valid answer")
    swatches = []
    for benefit, kind in [(True, "positive"), (False, "negative")]:
        for i, sample in enumerate(samples):
            color = S.BLUE if benefit else S.PURPLE
            n = sample.items.n[
                [_is_benefit(col) == benefit for col in sample.items.index]
            ].iloc[0]
            swatches.append(
                S.swatch(
                    color if i == 0 else TINT[color],
                    f"EMH-related {kind} effect, {sample.label} (n = {n:,})",
                )
            )
    S.legend(ax, swatches, loc="lower right")
    handles = _combination_panel(bx, samples)
    bx.set_xlabel("Share of respondents with valid answers to both questions")
    S.panel_title(ax, "(a) Each effect")
    S.panel_title(bx, "(b) Combinations")
    S.legend(fig, handles, loc="outside lower center", ncol=4)
    return fig


def plot_benefit_harm_association():
    """Heatmap of the adjusted odds ratio of each EMH negative effect for each EMH positive effect.

    Reads benefit_harm_coupling/logreg_added_adj_n_nonemh_effects (variable, harm, estimate, q_joint),
    the benefit terms only; the color is on the log odds ratio, and cells with q < 0.05 are outlined.

    Returns:
        The matplotlib Figure.
    """
    d = io.load(SECTION, "benefit_harm_coupling/logreg_added_adj_n_nonemh_effects")
    d = d[d["variable"].str.startswith("benefit_")]
    rows = [b for b in EMH_BENEFIT_COLS if b in set(d["variable"])]
    cols = list(dict.fromkeys(d.harm))
    m = d.set_index(["variable", "harm"])
    adj_or = [[m.loc[(r, c), "estimate"] for c in cols] for r in rows]
    q = [[m.loc[(r, c), "q_joint"] for c in cols] for r in rows]
    vals = np.log(adj_or)  # color only
    text = [
        [f"{adj_or[i][j]:.2f}{S.stars(q[i][j])}" for j in range(len(cols))]
        for i in range(len(rows))
    ]
    sig = [[v < ALPHA for v in row] for row in q]
    fig = S.figure(width="0.7", height=2.0)
    ax = fig.add_subplot()
    lim = np.log(4)
    cmap = S.diverging_cmap()
    norm = S.heatmap(
        ax,
        vals,
        [S.wrap(effect_name(r), 30) for r in rows],
        [S.wrap(effect_name(c), 22) for c in cols],
        cmap,
        -lim,
        lim,
        text=text,
        outline=sig,
        fontsize=S.SIZE["value"] + 0.5,
    )
    ax.set_xlabel("EMH-related negative effect")
    ax.set_ylabel("EMH-related\npositive effect")
    cb = S.colorbar(
        fig,
        ax,
        cmap,
        norm,
        ticks=np.log([0.25, 0.5, 1, 2, 4]),
        fraction=0.05,
        pad=0.03,
        aspect=18,
    )
    cb.ax.set_yticklabels(["0.25", "0.5", "1", "2", "4"])
    cb.set_label("Adjusted odds ratio (log scale)", fontsize=S.SIZE["note"] + 0.5)
    return fig


FIGURES = [
    ("fig18_emh_predictors", plot_emh_predictors),
    ("fig19_emh_substitutes_pairwise", plot_substitute_pairs),
    ("fig20_emh_substitutes_vs_domains", plot_substitutes_vs_domains),
    ("fig21_emh_benefit_harm_predictors", plot_benefit_harm_predictors),
    ("fig22_emh_benefit_harm_frequency", plot_benefit_harm_frequency),
    ("fig23_emh_benefit_harm_association", plot_benefit_harm_association),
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
