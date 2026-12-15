"""The headline figure: the positive and negative effects of chatbot use, and the household
activity categories in which AI replaced a professional or a paid product.

Every number drawn comes from results CSVs of two sections, so this module runs after both
(scripts/run_all.sh):
    outputs/results/adoption_benefits/ (run_effects.py): positive_effects,
        national_positive_effects and negative_effects (panel A; core sample, valid answers)
    outputs/results/composite_index/ (run_cbi.py): professional_or_paid (panel B; core sample,
        valid substitution answers)
"""

import matplotlib.ticker as mticker

from aibenefits.report.utils import io, labels
from aibenefits.report.utils import style as S

# The colors of the effects (positive, negative) and of their summary rows
POSITIVE, POSITIVE_SUMMARY = S.BLUE, S.NAVY
NEGATIVE, NEGATIVE_SUMMARY = S.PURPLE, S.PLUM
# The positive effects annotated with their number of US adults, by key
NATIONAL_KEYS = ["saved_time", "saved_money"]
# The negative effects drawn (the most reported); the rest are summarized in one row
SHOWN_NEGATIVE = 3
GAP = 0.6  # extra space between blocks of rows, in bar slots
CATEGORY_WRAP = 28  # panel B's category labels wrap at this many characters


def _bars(ax, rows):
    """Horizontal bars in blocks, top to bottom, with a value label at each bar's end.

    Args:
        ax: The axes.
        rows: A list of blocks; each block a list of (label, value, color, bold, note) rows.
            A row with value None prints its label only; note follows the value label.
    """
    y, position = [], 0.0
    for block in rows:
        for _ in block:
            y.append(position)
            position += 1
        position += GAP
    flat = [row for block in rows for row in block]
    for yi, (_, value, color, bold, note) in zip(y, flat):
        if value is None:
            continue
        ax.barh(yi, value, height=0.66, color=color, zorder=2)
        text = S.fmt_pct(value) + (f"   {note}" if note else "")
        ax.annotate(
            text,
            (value, yi),
            xytext=(2.5, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=S.SIZE["value"],
            color=S.text_color(color),
            fontweight="bold" if bold else "normal",
        )
    ax.set_yticks(y, [label for label, *_ in flat])
    for tick, (_, _, _, bold, _) in zip(ax.get_yticklabels(), flat):
        tick.set_fontweight("bold" if bold else "normal")
    ax.set_ylim(y[-1] + 0.6, -0.6)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(50))
    S.percent_axis(ax)
    S.category_axis(ax)
    S.value_grid(ax)


def _effects_rows():
    """Panel A's blocks: positive effects, then the most reported negative effects.

    Returns:
        Two blocks of _bars rows: "at least one positive effect" and the eight positive
        effects, most reported first, two of them annotated with their number of US adults;
        then "at least one negative effect", the SHOWN_NEGATIVE most reported negative effects
        and a row summarizing the rest.
    """
    positive = io.load(
        "adoption_benefits", "positive_effects", relabel={"label": labels.effect}
    )
    national = io.load(
        "adoption_benefits",
        "national_positive_effects",
        relabel={"label": labels.effect},
    )
    negative = io.load(
        "adoption_benefits", "negative_effects", relabel={"label": labels.effect}
    )
    any_positive = io.row(national, group="summary")
    adults = national.set_index("key")["adults_m"]
    positive_rows = [
        (any_positive["label"], any_positive["share_pct"], POSITIVE_SUMMARY, True, None)
    ]
    for _, row in positive.iterrows():
        note = (
            f"≈{adults[row['key']]:.0f}M US adults"
            if row["key"] in NATIONAL_KEYS
            else None
        )
        positive_rows.append((row["label"], row["share_pct"], POSITIVE, False, note))
    any_negative = io.row(negative, group="summary")
    effects = negative[negative.group == "effect"]
    shown, rest = effects.iloc[:SHOWN_NEGATIVE], effects.iloc[SHOWN_NEGATIVE:]
    negative_rows = [
        (any_negative["label"], any_negative["share_pct"], NEGATIVE_SUMMARY, True, None)
    ]
    negative_rows += [
        (row["label"], row["share_pct"], NEGATIVE, False, None)
        for _, row in shown.iterrows()
    ]
    negative_rows.append(
        (
            f"{len(rest)} other negative effects "
            f"({rest.share_pct.min():.0f}–{rest.share_pct.max():.0f}% each)",
            None,
            None,
            False,
            None,
        )
    )
    return [positive_rows, negative_rows]


def _replacement_rows():
    """Panel B's blocks: in at least one category, then each category, highest first.

    Returns:
        Two blocks of _bars rows: the summary row, and the ten categories by share (labels
        wrapped at CATEGORY_WRAP characters).
    """
    market = io.load(
        "composite_index", "professional_or_paid", relabel={"domain": labels.category}
    )
    summary = io.row(market, group="summary")
    domains = market[market.group == "domain"].sort_values(
        "share_pct", ascending=False, kind="stable"
    )
    return [
        [(summary["domain"], summary["share_pct"], POSITIVE_SUMMARY, True, None)],
        [
            (
                S.wrap(row["domain"], CATEGORY_WRAP),
                row["share_pct"],
                POSITIVE,
                False,
                None,
            )
            for _, row in domains.iterrows()
        ],
    ]


def plot_headline():
    """The headline figure, in two panels.

    (A) The share of current users reporting each positive effect and the most reported
    negative effects, with summary rows for at least one of each. (B) For each household
    activity category, the share of its users for whom AI replaced a professional or a paid
    product, with a summary row for at least one category.

    Returns:
        The matplotlib Figure.
    """
    fig, axes = S.subplots(1, 2, width="full", height=3.4)
    _bars(axes[0], _effects_rows())
    axes[0].set_xlabel("Share of chatbot users")
    S.panel_title(axes[0], "(a) Effects of using chatbots in everyday life")
    _bars(axes[1], _replacement_rows())
    axes[1].set_xlabel("Share of each category’s users")
    S.panel_title(axes[1], "(b) Hire a professional or pay for a service less")
    return fig


FIGURES = [
    ("fig00_headline", plot_headline),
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
