"""HAI figure style, modeled on the charts in the Stanford HAI AI Index Report 2026.

Everything visual that is shared across figures lives here: fonts and sizes, the color
palette, axis/grid/legend conventions, and small helpers for the marks the paper reuses
(value-labeled bars, an "all users" legend tick, annotated heatmaps, panel labels).
Figure scripts in ``aibenefits/report/figures/`` take every color and size from this file.

Conventions taken from the AI Index 2026 PDF (fonts, sizes and colors were read from the
PDF itself):

* Typeface: Circular Std (Book for text, Bold for emphasis). Circular is a commercial font;
  if it is installed it is used, otherwise the bundled Figtree (SIL OFL, a close geometric
  stand-in) is used, with DejaVu Sans as a glyph fallback for math symbols.
* Sizes, at final print size (figures are drawn at the width they appear in the paper,
  6.5 in = \\linewidth): 7.5 pt tick and category labels, 7.5 pt axis titles, 7 pt value
  labels, 7 pt legends, 8.5 pt bold panel labels. No chart titles or subtitles.
* Colors: HAI blue #1C78B9 is the primary series; lavender #EAACFF, dark teal #0D6B6F and
  purple #862995 follow; sequential scales are single-hue blues; diverging scales run
  purple -> light gray -> blue.
* Marks: flat bars with no outline, value labels at the bar end in the series color,
  black category axis line, very light gridlines on the value axis only, no top/right spines,
  boxed legend with square swatches and a thin black frame.
"""

import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# Page geometry (inches). The paper uses \textwidth = 6.5in (arxiv.sty).
# ---------------------------------------------------------------------------
TEXT_WIDTH = 6.5
WIDTH = {"full": TEXT_WIDTH, "0.7": 0.7 * TEXT_WIDTH, "half": 0.49 * TEXT_WIDTH}

# ---------------------------------------------------------------------------
# Typography
# ---------------------------------------------------------------------------
FONT_DIR = Path(__file__).resolve().parent / "fonts"
SIZE = {
    "tick": 7.5,  # tick labels and category labels
    "axis": 7.5,  # axis titles
    "value": 7.0,  # numbers printed next to marks
    "legend": 7.0,
    "panel": 8.5,  # bold panel labels "A", "(a) ..."
    "note": 6.5,  # small in-plot annotations (n's, ranges)
}

# ---------------------------------------------------------------------------
# Colors (hex values sampled from the AI Index 2026 PDF)
# ---------------------------------------------------------------------------
BLUE = "#1C78B9"  # HAI primary blue
LAVENDER = "#EAACFF"  # HAI secondary (light purple)
TEAL = "#0D6B6F"  # dark teal
PURPLE = "#862995"  # deep purple
LIGHT_BLUE = "#73D9FF"
NAVY = "#162D5C"
MAGENTA = "#C65CD5"
AQUA = "#1CC4B9"
PALE_CYAN = "#9CF1F1"
PLUM = "#4D1F52"

INK = "#000000"  # text
INK_2 = "#444444"  # secondary text, axis ticks
INK_3 = "#7F7F7F"  # muted text
GRID = "#E6E6E6"
GRAY = "#BDBDBD"  # neutral fill ("not significant", "other")
LIGHT_GRAY = "#E9E9E9"
BAR_TRACK = "#EFEFEF"

# Fixed categorical order: never cycle, never reorder by rank.
CATEGORICAL = [BLUE, LAVENDER, TEAL, PURPLE, LIGHT_BLUE, NAVY, MAGENTA, AQUA]

# Single-hue sequential blues (AI Index choropleth steps), light -> dark.
BLUES = [
    "#F2F9FE",
    "#DFF3FF",
    "#B3D9F1",
    "#80BEDE",
    "#5AA2C8",
    "#3C89B5",
    "#1C78B9",
    "#1A5A95",
    "#124378",
    "#0D2C5A",
]

# Entities that recur across sections get one fixed color each.
CHATBOT_COLORS = {
    "ChatGPT": BLUE,
    "Gemini": LAVENDER,
    "Claude": TEAL,
    "Grok": PURPLE,
    "Meta AI": GRAY,
}
CHATBOT_MARKERS = {
    "ChatGPT": "o",
    "Gemini": "s",
    "Claude": "D",
    "Grok": "^",
    "Meta AI": "v",
}
GROUP_COLORS = {"current": BLUE, "light": LIGHT_BLUE, "lapsed": PURPLE}
GROUP_MARKERS = {"current": "o", "light": "s", "lapsed": "D"}

# Text drawn in a series color must stay legible on white: light tints are swapped
# for a darker step of the same hue.
_TEXT_SAFE = {
    LAVENDER: MAGENTA,
    LIGHT_BLUE: "#1A9AD6",
    PALE_CYAN: "#1C9E96",
    GRAY: INK_2,
}


def text_color(color: str) -> str:
    """Color for a value label drawn next to a mark of `color`.

    Light tints (lavender, light blue, pale cyan, gray) are swapped for a darker step of the
    same hue so the text stays legible on white; other colors are returned unchanged.

    Args:
        color: The mark's color (a hex string, or any matplotlib color).

    Returns:
        The color to draw the label in.
    """
    return _TEXT_SAFE.get(color.upper() if isinstance(color, str) else color, color)


def ink_on(fill) -> str:
    """Black or white text, whichever reads better on `fill`.

    Args:
        fill: The background color (any matplotlib color).

    Returns:
        "white" if the fill's relative luminance is below 0.5, else INK (black).
    """
    r, g, b = to_rgb(fill)
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if luminance < 0.5 else INK


def sequential_cmap(colors=None, name="hai_blues"):
    """A sequential colormap interpolated through a list of colors, light to dark.

    Args:
        colors: The color steps (default: BLUES).
        name: The colormap's name.

    Returns:
        A matplotlib LinearSegmentedColormap.
    """
    return LinearSegmentedColormap.from_list(name, colors or BLUES)


def diverging_cmap(name="hai_purple_blue"):
    """A diverging colormap: purple (negative) -> light gray -> blue (positive).

    Args:
        name: The colormap's name.

    Returns:
        A matplotlib LinearSegmentedColormap.
    """
    return LinearSegmentedColormap.from_list(
        name,
        [PLUM, PURPLE, MAGENTA, "#E9C6F2", "#F2F2F2", "#B3D9F1", "#5AA2C8", BLUE, NAVY],
    )


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
def _register_fonts() -> list[str]:
    """Register the bundled fonts with matplotlib and list the font families to use.

    Every .ttf in FONT_DIR is added to matplotlib's font manager. Circular Std is used first
    if it is installed (under any of its family names), then Figtree, then DejaVu Sans.

    Returns:
        The font families in order of preference, for rcParams["font.family"].
    """
    for path in FONT_DIR.glob("*.ttf"):
        font_manager.fontManager.addfont(str(path))
    installed = {f.name for f in font_manager.fontManager.ttflist}
    families = [
        f for f in ("Circular Std", "CircularStd", "Circular") if f in installed
    ]
    return families + ["Figtree", "DejaVu Sans"]


def apply() -> None:
    """Set matplotlib rcParams to the HAI style.

    Call once before drawing. Sets the fonts (_register_fonts), sizes (SIZE), colors, spines,
    tick, legend and grid defaults, and the saving defaults (300 dpi, tight bounding box,
    embedded TrueType fonts).
    """
    families = _register_fonts()
    mpl.rcParams.update(
        {
            "font.family": families,
            "font.size": SIZE["tick"],
            "font.weight": "normal",
            "text.color": INK,
            "mathtext.fontset": "custom",
            "mathtext.rm": families[0],
            "mathtext.it": families[0],
            "mathtext.bf": families[0] + ":bold",
            "axes.labelsize": SIZE["axis"],
            "axes.labelcolor": INK,
            "axes.labelpad": 4,
            "axes.titlesize": SIZE["panel"],
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 6,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "white",
            "axes.axisbelow": True,
            "axes.grid": False,
            "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "grid.linestyle": "-",
            "xtick.labelsize": SIZE["tick"],
            "ytick.labelsize": SIZE["tick"],
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.pad": 3,
            "ytick.major.pad": 3,
            "legend.fontsize": SIZE["legend"],
            "legend.frameon": True,
            "legend.edgecolor": INK,
            "legend.fancybox": False,
            "legend.framealpha": 1,
            "legend.borderpad": 0.5,
            "legend.handlelength": 0.9,
            "legend.handleheight": 0.9,
            "legend.handletextpad": 0.5,
            "legend.labelspacing": 0.35,
            "legend.borderaxespad": 0.6,
            "lines.linewidth": 1.5,
            "lines.markersize": 5,
            "patch.linewidth": 0,
            "figure.facecolor": "white",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    # Legend frame line width has no rcParam; `legend()` below sets it to 0.6 pt.


def figure(width="full", height=3.0, **kwargs):
    """New figure at print size, with constrained layout unless `layout` is given.

    Args:
        width: A key of WIDTH ("full", "0.7", "half") or a width in inches.
        height: The height in inches.
        **kwargs: Passed on to matplotlib.pyplot.figure.

    Returns:
        The matplotlib Figure.
    """
    w = WIDTH.get(width, width) if isinstance(width, str) else width
    kwargs.setdefault("layout", "constrained")
    return plt.figure(figsize=(w, height), **kwargs)


def subplots(nrows=1, ncols=1, width="full", height=3.0, **kwargs):
    """New figure and grid of axes at print size, with constrained layout unless `layout` is given.

    Args:
        nrows: The number of rows of axes.
        ncols: The number of columns of axes.
        width: A key of WIDTH ("full", "0.7", "half") or a width in inches.
        height: The height in inches.
        **kwargs: Passed on to matplotlib.pyplot.subplots.

    Returns:
        (fig, axes): the matplotlib Figure and its axes, as plt.subplots returns them.
    """
    w = WIDTH.get(width, width) if isinstance(width, str) else width
    kwargs.setdefault("layout", "constrained")
    return plt.subplots(nrows, ncols, figsize=(w, height), **kwargs)


# ---------------------------------------------------------------------------
# Axis helpers
# ---------------------------------------------------------------------------
def value_grid(ax, axis="x") -> None:
    """Light gridlines on the value axis only, drawn below the marks.

    Args:
        ax: The axes.
        axis: The value axis, "x" or "y".
    """
    ax.grid(True, axis=axis, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def category_axis(ax, axis="y") -> None:
    """Category axis: black axis line, no tick marks.

    Args:
        ax: The axes.
        axis: The category axis, "y" or "x"; its tick marks get zero length and 4 pt padding.
    """
    ax.tick_params(axis=axis, length=0, pad=4)


def percent_axis(ax, axis="x", decimals=0, symbol="%") -> None:
    """Format an axis's tick labels as percentages of values on a 0-100 scale.

    Args:
        ax: The axes.
        axis: "x" or "y".
        decimals: Decimal places in the tick labels.
        symbol: The suffix after each number.
    """
    fmt = mpl.ticker.PercentFormatter(xmax=100, decimals=decimals, symbol=symbol)
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def panel_label(ax, text, x=0.0, y=1.0, pad_pt=8, ha="left", transform=None) -> None:
    """Bold panel label above the axes' top-left corner, aligned with the figure edge.

    Args:
        ax: The axes.
        text: The label.
        x: The anchor's x position, in axes fraction (or in `transform` coordinates).
        y: The anchor's y position, in axes fraction (or in `transform` coordinates).
        pad_pt: The offset above the anchor, in points.
        ha: Horizontal alignment of the label at the anchor.
        transform: The coordinate system of (x, y) (default: "axes fraction").
    """
    ax.annotate(
        text,
        xy=(x, y),
        xycoords=transform or "axes fraction",
        xytext=(0, pad_pt),
        textcoords="offset points",
        ha=ha,
        va="bottom",
        fontsize=SIZE["panel"],
        fontweight="bold",
        color=INK,
        annotation_clip=False,
    )


def panel_title(ax, text) -> None:
    """Panel label placed as the axes title, marked for align_panel_titles.

    align_panel_titles later moves it flush with the left edge of the panel's tick labels (HAI
    titles align with the label column). A leading "(a) " is written as "A  " (panel_letter).

    Args:
        ax: The axes.
        text: The panel label.
    """
    ax.set_title(
        panel_letter(text), loc="left", fontsize=SIZE["panel"], fontweight="bold", pad=6
    )
    ax._hai_panel_title = True


def panel_letter(text) -> str:
    """Panels are labeled with a capital letter everywhere: "(a) Title" -> "A  Title".

    Args:
        text: A panel label.

    Returns:
        The label with a leading "(x) " replaced by the capital letter and two spaces;
        other labels are returned unchanged.
    """
    return re.sub(r"^\(([a-z])\) ", lambda m: m[1].upper() + "  ", text)


# Display wording. The paper calls the ten survey domains "household activity categories".
# utils.io.save() rewrites the drawn text with these rules before saving.
# (Names of categories, effects and alternatives are in labels.py.)
TERMS_PHRASE = [  # (old, new) replaced wherever they occur in a text
    ("Number of personal-use domains", "Number of household activity categories"),
    ("No personal-use domain selected", "No household activity category selected"),
    ("3+ personal-use domains", "3+ household activity categories"),
    ("Personal-use domains", "Household activity categories"),
    ("Same number of domains", "Same number of categories"),
    ("in at least one domain vs never", "in at least one category vs never"),
    ("All domains", "All categories"),
    ("EMH minus the row use domain", "EMH minus the row category"),
    ("LifeVal domain weights", "LifeVal category weights"),
    ("+ Use cases", "+ Household activity categories"),
    ("Benefit only", "Positive effect only"),
    ("Harm only", "Negative effect only"),
    ("CBI", "Benefits index"),
    ("C  Incorrect information", "C  Received incorrect\n     information"),
    ("All users (panel a)", "All users (panel A)"),
    (
        "Replaced a professional\nor paid product",
        "Replaced a professional or\npaid product or service",
    ),
]
TERMS_WHOLE = {  # texts replaced only when they are the whole label
    "Use cases": "Household activity categories",
    "Use domain": "Household activity category",
    "Harms": "Negative effects",  # the survey's term
}


def terminology(s: str) -> str:
    """The paper's terminology for one piece of figure text.

    A text that is a whole key of TERMS_WHOLE is replaced outright; "<n> domain(s)" becomes
    "<n> category"/"<n> categories"; otherwise every TERMS_PHRASE replacement is applied in turn.

    Args:
        s: The text.

    Returns:
        The rewritten text.
    """
    if s in TERMS_WHOLE:
        return TERMS_WHOLE[s]
    m = re.fullmatch(r"(\d+\+?) domains?", s)
    if m:
        return f"{m.group(1)} categor{'y' if m.group(1) == '1' else 'ies'}"
    for old, new in TERMS_PHRASE:
        s = s.replace(old, new)
    return s


def relabel(fig) -> None:
    """Apply terminology() to every text in a figure.

    This covers titles, labels, legends, annotations and tick labels; fixed tick labels are
    rewritten in their formatter (FixedFormatter or FuncFormatter), which redraws them.

    Args:
        fig: The matplotlib Figure, changed in place.
    """
    from matplotlib.text import Text
    from matplotlib.ticker import FixedFormatter, FuncFormatter

    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if isinstance(fmt, FixedFormatter):
                fmt.seq = [terminology(str(s)) for s in fmt.seq]
            elif isinstance(
                fmt, FuncFormatter
            ):  # set_yticks(ticks, labels) on matplotlib >= 3.5
                fmt.func = lambda x, pos=None, f=fmt.func: terminology(str(f(x, pos)))
    for t in fig.findobj(Text):
        s = t.get_text()
        new = terminology(s)
        if new != s:
            t.set_text(new)


def align_panel_titles(fig) -> None:
    """Shift every panel title left to the start of its y tick labels.

    Only titles set by panel_title are moved. Panels stacked in one column (same left edge)
    share the leftmost start. The figure is drawn to measure the labels, so call this before
    saving.

    Args:
        fig: The matplotlib Figure, changed in place.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    columns = {}  # left edge of the axes -> [(axes, start of the tick labels in pixels)]
    for ax in fig.get_axes():
        if not getattr(ax, "_hai_panel_title", False):
            continue
        bbox = ax.yaxis.get_tightbbox(renderer)
        left = ax.get_window_extent(renderer).x0
        columns.setdefault(round(left), []).append(
            (ax, min(left, bbox.x0) if bbox else left)
        )
    for panels in columns.values():
        start = min(x for _, x in panels)
        for ax, _ in panels:
            ax._left_title.set_x(ax.transAxes.inverted().transform((start, 0))[0])


def legend(ax_or_fig, handles, loc="lower right", ncol=1, frame=True, **kwargs):
    """A legend in the HAI style: legend font size and, if framed, a thin black frame.

    Args:
        ax_or_fig: The axes or figure to draw the legend on.
        handles: The legend handles (e.g. from swatch, marker_handle, tick_handle).
        loc: The legend location.
        ncol: The number of columns.
        frame: Whether to draw the frame (0.6 pt, INK).
        **kwargs: Passed on to the legend() call.

    Returns:
        The matplotlib Legend.
    """
    kwargs.setdefault("fontsize", SIZE["legend"])
    leg = ax_or_fig.legend(handles=handles, loc=loc, ncol=ncol, frameon=frame, **kwargs)
    if frame:
        leg.get_frame().set_linewidth(0.6)
        leg.get_frame().set_edgecolor(INK)
    return leg


def swatch(color, label, **kwargs) -> Patch:
    """A square legend swatch with no outline.

    Args:
        color: The fill color.
        label: The legend label.
        **kwargs: Passed on to matplotlib.patches.Patch.

    Returns:
        The Patch handle.
    """
    return Patch(facecolor=color, edgecolor="none", label=label, **kwargs)


def marker_handle(marker, color, label, size=5, edge=None, **kwargs) -> Line2D:
    """A legend handle showing a single marker, with no line.

    Args:
        marker: The matplotlib marker code.
        color: The marker's face color.
        label: The legend label.
        size: The marker size in points.
        edge: The marker's edge color (default: `color`).
        **kwargs: Passed on to matplotlib.lines.Line2D.

    Returns:
        The Line2D handle.
    """
    return Line2D(
        [],
        [],
        marker=marker,
        linestyle="",
        markersize=size,
        markerfacecolor=color,
        markeredgecolor=edge or color,
        markeredgewidth=0.6,
        label=label,
        **kwargs,
    )


def tick_handle(label="All users", color=INK) -> Line2D:
    """A legend handle for a vertical "all users" tick.

    Args:
        label: The legend label.
        color: The tick's color.

    Returns:
        The Line2D handle.
    """
    return Line2D(
        [],
        [],
        marker="|",
        linestyle="",
        markersize=7,
        markeredgewidth=1.2,
        color=color,
        label=label,
    )


# ---------------------------------------------------------------------------
# Mark helpers
# ---------------------------------------------------------------------------
def fmt_pct(v, decimals=0) -> str:
    """Format a value on a 0-100 scale as a percentage, e.g. 42.3 -> "42%".

    Args:
        v: The value.
        decimals: Decimal places.

    Returns:
        The formatted string.
    """
    return f"{v:.{decimals}f}%"


def barh(
    ax,
    labels,
    values,
    color=BLUE,
    height=0.62,
    value_fmt=None,
    xerr=None,
    label_pad=3,
    value_color=None,
    zorder=2,
):
    """Horizontal bars, top-to-bottom in the order given, values printed at the bar end.

    Args:
        ax: The axes.
        labels: The category labels, top to bottom.
        values: The bar lengths.
        color: One color for every bar, or a list with one per bar.
        height: The bar height.
        value_fmt: A function formatting a value for its label; None prints no labels.
        xerr: (lo, hi) arrays of interval ends, drawn as error bars; value labels then sit at
            the upper end.
        label_pad: The gap between the bar (or interval) end and its label, in points.
        value_color: The labels' color (default: text_color of each bar's color).
        zorder: The bars' z-order; error bars are drawn one above.

    Returns:
        The bars' y positions.
    """
    y = np.arange(len(labels))
    colors = (
        color if isinstance(color, (list, tuple, np.ndarray)) else [color] * len(labels)
    )
    ax.barh(y, values, color=colors, height=height, zorder=zorder)
    if xerr is not None:
        lo, hi = xerr
        ax.errorbar(
            values,
            y,
            xerr=[np.asarray(values) - lo, hi - np.asarray(values)],
            fmt="none",
            ecolor=INK_2,
            elinewidth=0.7,
            capsize=1.8,
            capthick=0.7,
            zorder=zorder + 1,
        )
    if value_fmt is not None:
        ends = values if xerr is None else xerr[1]
        for yi, v, end, c in zip(y, values, ends, colors):
            ax.annotate(
                value_fmt(v),
                (end, yi),
                xytext=(label_pad, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=SIZE["value"],
                color=value_color or text_color(c),
            )
    ax.set_yticks(y, labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    category_axis(ax, "y")
    value_grid(ax, "x")
    return y


def heatmap(
    ax,
    values,
    row_labels,
    col_labels,
    cmap,
    vmin,
    vmax,
    fmt=None,
    text=None,
    gap=1.5,
    outline=None,
    bold=None,
    fontsize=None,
):
    """Annotated heatmap with white gaps between cells (no axes frame).

    A NaN cell is left empty, unless `text` gives it a label, in which case it is drawn in
    LIGHT_GRAY. Each label is drawn in black or white, whichever reads better on its cell.

    Args:
        ax: The axes.
        values: A 2-D array of cell values (rows x columns).
        row_labels: The row labels, top to bottom.
        col_labels: The column labels, left to right.
        cmap: The colormap.
        vmin: The value at the bottom of the color scale.
        vmax: The value at the top of the color scale.
        fmt: A function formatting a cell value for its label (default: no decimals).
        text: A 2-D list of cell labels, used instead of the formatted values.
        gap: The width of the white gaps between cells.
        outline: A 2-D boolean list; true cells get a black outline.
        bold: A 2-D boolean list; true cells get a bold label.
        fontsize: The labels' font size (default: SIZE["value"]).

    Returns:
        The Normalize mapping values to the colormap (for colorbar).
    """
    values = np.asarray(values, dtype=float)
    nr, nc = values.shape
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    for i in range(nr):
        for j in range(nc):
            v = values[i, j]
            if np.isnan(v) and (text is None or not text[i][j]):
                continue
            fill = LIGHT_GRAY if np.isnan(v) else cmap(norm(v))
            ax.add_patch(
                mpl.patches.Rectangle(
                    (j - 0.5, i - 0.5),
                    1,
                    1,
                    facecolor=fill,
                    edgecolor="white",
                    linewidth=gap,
                    zorder=1,
                )
            )
            label = text[i][j] if text is not None else (fmt(v) if fmt else f"{v:.0f}")
            if label:
                weight = "bold" if (bold is not None and bold[i][j]) else "normal"
                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    fontsize=fontsize or SIZE["value"],
                    fontweight=weight,
                    color=ink_on(fill),
                    zorder=3,
                )
            if outline is not None and outline[i][j]:
                ax.add_patch(
                    mpl.patches.Rectangle(
                        (j - 0.5, i - 0.5),
                        1,
                        1,
                        facecolor="none",
                        edgecolor=INK,
                        linewidth=1.1,
                        zorder=4,
                        clip_on=False,
                    )
                )
    ax.set_xlim(-0.5, nc - 0.5)
    ax.set_ylim(nr - 0.5, -0.5)
    ax.set_xticks(range(nc), col_labels)
    ax.set_yticks(range(nr), row_labels)
    ax.tick_params(length=0)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    return norm


def colorbar(
    fig,
    ax,
    cmap,
    norm,
    label=None,
    orientation="vertical",
    ticks=None,
    fraction=0.04,
    pad=0.02,
    **kwargs,
):
    """A colorbar for a colormap and norm, with no outline and small tick labels.

    Args:
        fig: The matplotlib Figure.
        ax: The axes (or axes list) the colorbar takes its space from.
        cmap: The colormap.
        norm: The Normalize (e.g. from heatmap).
        label: The colorbar's label, if any.
        orientation: "vertical" or "horizontal".
        ticks: The tick positions (default: matplotlib's).
        fraction: The fraction of the axes' size given to the colorbar.
        pad: The gap between the axes and the colorbar.
        **kwargs: Passed on to Figure.colorbar.

    Returns:
        The matplotlib Colorbar.
    """
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(
        sm,
        ax=ax,
        orientation=orientation,
        fraction=fraction,
        pad=pad,
        ticks=ticks,
        **kwargs,
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=SIZE["note"] + 0.5, length=2, width=0.5, color=INK_2)
    if label:
        cb.set_label(label, fontsize=SIZE["note"] + 0.5)
    return cb


def axis_note(ax, note, lines=1):
    """Small gray note under the x-axis label (n's and similar), right-aligned.

    Space is reserved by padding the axis label with blank lines, so constrained layout keeps
    working; the note itself is left out of the layout.

    Args:
        ax: The axes.
        note: The note's text.
        lines: The number of lines the note takes.

    Returns:
        The note's matplotlib Annotation.
    """
    ax.set_xlabel(ax.get_xlabel() + "\n" * (lines + 1) + " ")
    t = ax.annotate(
        note,
        xy=(1, 0),
        xycoords=(ax.transAxes, ax.xaxis.label),
        xytext=(0, 1),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=SIZE["note"],
        color=INK_3,
    )
    t.set_in_layout(False)
    return t


def stars(q) -> str:
    """Significance stars for a p- or q-value: "***" < 0.001, "**" < 0.01, "*" < 0.05.

    Args:
        q: The p- or q-value; None or NaN gives no stars.

    Returns:
        The stars, or "" if not significant at 0.05.
    """
    if q is None or (isinstance(q, float) and np.isnan(q)):
        return ""
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def wrap(text, width=28) -> str:
    """Wrap a label; a trailing significance star stays on the last line.

    A trailing " *" is removed before wrapping and appended as a thin space and "*". Words and
    hyphenated words are not broken, and a parenthetical that fits on one line is kept whole
    ("Label / (two words)", not "Label (two / words)").

    Args:
        text: The label.
        width: The maximum line width in characters.

    Returns:
        The label with lines joined by newlines.
    """
    import textwrap

    text = str(text)
    star = ""
    if text.endswith(" *"):
        text, star = text[:-2], "\u2009*"
    glue = "\x00"  # stands in for the spaces of a parenthetical that fits on one line
    text = re.sub(
        r"\([^()]*\)",
        lambda m: m[0].replace(" ", glue) if len(m[0]) <= width else m[0],
        text,
    )
    lines = textwrap.wrap(
        text, width=width, break_on_hyphens=False, break_long_words=False
    )
    return "\n".join(line.replace(glue, " ") for line in lines) + star
