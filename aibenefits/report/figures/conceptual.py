"""The two text-only diagrams (no data): the household activity taxonomy and the survey structure.

Both diagrams are laid out in points on a canvas the width of the page text block
(468 pt = 6.5 in), with y running downward, so every font size below is the printed size.
"""

import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from aibenefits.report.utils import io, labels
from aibenefits.report.utils import style as S

W = 468.0  # canvas width in points
CHAR = 0.5  # average glyph width as a fraction of the font size (Figtree/Circular)


def canvas(height_pt):
    """A blank figure the width of the text block, with axes in points and y running down.

    Args:
        height_pt: The figure's height in points.

    Returns:
        (fig, ax): the matplotlib Figure and its full-figure axes, with the axis hidden.
    """
    fig = plt.figure(figsize=(W / 72, height_pt / 72), layout=None)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(height_pt, 0)
    ax.axis("off")
    return fig, ax


def wrap(text, width_pt, size):
    """Wrap text to a width in points, estimating glyph width from the font size.

    Args:
        text: The text.
        width_pt: The width available, in points.
        size: The font size, in points.

    Returns:
        The list of lines (at least 8 characters wide each).
    """
    return textwrap.wrap(text, width=max(8, int(width_pt / (size * CHAR))))


def text(
    ax,
    x,
    y,
    s,
    size=7.0,
    weight="normal",
    color=S.INK,
    style="normal",
    ha="left",
    va="top",
    **kw,
):
    """Draw one line of text at a point, in the diagrams' default style.

    Args:
        ax: The axes from canvas.
        x: The anchor's x, in points.
        y: The anchor's y, in points from the top.
        s: The text.
        size: The font size, in points.
        weight: The font weight.
        color: The text color.
        style: The font style ("normal" or "italic").
        ha: The horizontal alignment.
        va: The vertical alignment.
        **kw: Further keyword arguments of ax.text (e.g. zorder).
    """
    ax.text(
        x,
        y,
        s,
        fontsize=size,
        fontweight=weight,
        color=color,
        fontstyle=style,
        ha=ha,
        va=va,
        linespacing=1.2,
        **kw,
    )


def box(ax, x, y, w, h, fill="white", edge=None, lw=0.8, ls="-", z=1):
    """Draw a rectangle with its top-left corner at (x, y).

    Args:
        ax: The axes from canvas.
        x: The left edge, in points.
        y: The top edge, in points from the top.
        w: The width, in points.
        h: The height, in points.
        fill: The fill color.
        edge: The edge color (None for no edge).
        lw: The edge line width.
        ls: The edge line style.
        z: The z-order.
    """
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor=fill,
            edgecolor=edge or "none",
            linewidth=lw if edge else 0,
            linestyle=ls,
            zorder=z,
        )
    )


def arrow(ax, p0, p1, color=S.INK_2, lw=0.9, style="-|>", ls="-", head=5):
    """Draw an arrow (or, with style="-", a plain line) from p0 to p1.

    Args:
        ax: The axes from canvas.
        p0: The start (x, y), in points.
        p1: The end (x, y), in points.
        color: The color.
        lw: The line width.
        style: The matplotlib arrow style; "-" draws no head.
        ls: The line style.
        head: The head's size; its length and width scale with it.
    """
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle=f"{style},head_length={head * 0.11},head_width={head * 0.07}"
            if style != "-"
            else "-",
            color=color,
            linewidth=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=10,
            zorder=5,
        )
    )


def badge(ax, x, y, s, color, r=5.2, size=5.8):
    """Draw a filled circle centered at (x, y) with bold white text in it.

    Args:
        ax: The axes from canvas.
        x: The center's x, in points.
        y: The center's y, in points from the top.
        s: The text (a category number).
        color: The circle's color.
        r: The radius, in points.
        size: The font size, in points.
    """
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor="none", zorder=6))
    ax.text(
        x,
        y + 0.2,
        s,
        ha="center",
        va="center",
        fontsize=size,
        fontweight="bold",
        color="white",
        zorder=7,
    )


# ---------------------------------------------------------------------------
# Household activity taxonomy
# ---------------------------------------------------------------------------
# Each item: category number, qualifier (category 5 appears in two boxes), ATUS codes. The name
# and the survey wording come from labels.py.
FUNCTIONS = {
    "A": dict(
        title="A. Acquire the means to earn",
        sub="Skills and a job come before income.",
        color=S.TEAL,
        items=[
            (1, "", "ATUS 06 Education (0603 Research and homework)"),
            (10, "", "ATUS 0504 Job search and interviewing"),
        ],
    ),
    "B": dict(
        title="B. Manage income",
        sub="Budget, save, file, and plan.",
        color=S.BLUE,
        items=[
            (
                6,
                "",
                "ATUS 020901 Financial management; 0802 Financial services and banking",
            )
        ],
    ),
    "C": dict(
        title="C. Consume to sustain the person and the home",
        sub="Necessities: body, mind, relationships, household, essential goods.",
        color=S.PURPLE,
        items=[
            (
                2,
                "",
                "ATUS 0103 Health-related self care; 0804 Medical and care services; "
                "13 Sports, exercise, and recreation",
            ),
            (
                4,
                "",
                "No ATUS category of its own (nearest: 0103 self care; 120301 relaxing, "
                "thinking)",
            ),
            (
                3,
                "",
                "ATUS 1201 Socializing and communicating; 16 Telephone calls; 03 and 04 "
                "Caring for and helping household and nonhousehold members",
            ),
            (
                9,
                "",
                "ATUS 02 Household activities; 03 Caring for household members; "
                "09 Household services",
            ),
            (5, "(essential goods)", "ATUS 0701 Shopping; 0702 Researching purchases"),
        ],
        note="Category 5 spans necessities (here) and discretionary spending (D).",
    ),
    "D": dict(
        title="D. Consume beyond necessities",
        sub="Discretionary: leisure, self-expression, travel.",
        color=S.MAGENTA,
        items=[
            (
                8,
                "",
                "ATUS 1203 Relaxing and leisure (incl. hobbies); 13 Recreation; "
                "0203 to 0208 making and repairing",
            ),
            (
                5,
                "(discretionary purchases and travel)",
                "ATUS 0702 Researching purchases; 18 Traveling; 1204 Arts and entertainment",
            ),
        ],
    ),
    "E": dict(
        title="E. Comply with the state and with institutions (throughout the cycle)",
        sub=None,
        color=S.INK_2,
        items=[
            (
                7,
                "",
                "ATUS 10 Government services and civic obligations; 0803 Legal services; "
                "0209 Household management",
            )
        ],
        note="Obligations that attach to earning, owning, and consuming: taxes are filed "
        "in B, but permits, claims, benefits, and disputes arise everywhere.",
    ),
}
T_HEAD, T_SUB, T_ITEM, T_ATUS, T_NOTE = 7.0, 6.0, 6.4, 5.6, 5.6


def function_box(ax, key, x, y, w, draw=True):
    """Draw one household-function box and return its height.

    The box has a colored header (title and subtitle), one entry per category (number
    badge, name, survey wording if it differs, ATUS codes) and an optional note. With
    draw=False it only measures, so a layout can be planned before drawing.

    Args:
        ax: The axes from canvas (unused with draw=False).
        key: A key of FUNCTIONS.
        x: The box's left edge, in points.
        y: The box's top edge, in points from the top.
        w: The box's width, in points.
        draw: Whether to draw the box, or only measure it.

    Returns:
        The box's height, in points.
    """
    f = FUNCTIONS[key]
    pad = 6
    # header
    head_lines = wrap(f["title"], w - 2 * pad, T_HEAD)
    sub_lines = wrap(f["sub"], w - 2 * pad, T_SUB) if f["sub"] else []
    hh = pad + len(head_lines) * T_HEAD * 1.22 + len(sub_lines) * T_SUB * 1.25 + pad - 1
    if draw:
        box(ax, x, y, w, hh, fill=f["color"], z=2)
        yy = y + pad
        for line in head_lines:
            text(
                ax,
                x + pad,
                yy,
                line,
                size=T_HEAD,
                weight="bold",
                color="white",
                zorder=3,
            )
            yy += T_HEAD * 1.22
        for line in sub_lines:
            text(
                ax,
                x + pad,
                yy + 0.5,
                line,
                size=T_SUB,
                style="italic",
                color="white",
                zorder=3,
            )
            yy += T_SUB * 1.25
    yy = y + hh
    text_x = x + pad + 15
    tw = w - (text_x - x) - pad
    for i, (num, qualifier, atus) in enumerate(f["items"]):
        yy += 4.5
        name, survey, _ = labels.CATEGORIES[num]
        t_lines = wrap(f"{name} {qualifier}".strip(), tw, T_ITEM)
        s_lines = [] if survey == name else wrap(survey, tw, T_ATUS)
        a_lines = wrap(atus, tw, T_ATUS)
        if draw:
            badge(
                ax,
                x + pad + 5,
                yy + T_ITEM * 0.55,
                str(num),
                f["color"],
                r=4.8,
                size=5.4,
            )
            for line in t_lines:
                text(ax, text_x, yy, line, size=T_ITEM, weight="bold", zorder=3)
                yy += T_ITEM * 1.22
            yy += 1
            for line in s_lines:
                text(ax, text_x, yy, line, size=T_ATUS, zorder=3)
                yy += T_ATUS * 1.25
            for line in a_lines:
                text(ax, text_x, yy, line, size=T_ATUS, color=S.INK_2, zorder=3)
                yy += T_ATUS * 1.25
        else:
            yy += (
                len(t_lines) * T_ITEM * 1.22
                + 1
                + (len(s_lines) + len(a_lines)) * T_ATUS * 1.25
            )
        yy += 3.5
        if draw and (i < len(f["items"]) - 1 or f.get("note")):
            ax.plot([x, x + w], [yy, yy], color="#DADADA", lw=0.5, zorder=3)
    if f.get("note"):
        yy += 4
        n_lines = wrap(f["note"], w - 2 * pad, T_NOTE)
        for line in n_lines:
            if draw:
                text(
                    ax,
                    x + pad,
                    yy,
                    line,
                    size=T_NOTE,
                    style="italic",
                    color=S.INK_2,
                    zorder=3,
                )
            yy += T_NOTE * 1.25
        yy += 3
    h = yy - y
    if draw:
        box(ax, x, y, w, h, fill="white", edge=f["color"], lw=0.9, z=1)
    return h


def section_header(ax, x, y, w, left, right, h=15):
    """Draw a gray header band with bold text on the left and italic text on the right.

    Args:
        ax: The axes from canvas.
        x: The band's left edge, in points.
        y: The band's top edge, in points from the top.
        w: The band's width, in points.
        left: The left-aligned title.
        right: The right-aligned italic text ("" for none).
        h: The band's height, in points.
    """
    box(ax, x, y, w, h, fill="#F2F2F2", z=1)
    text(ax, x + 7, y + h / 2, left, size=7.3, weight="bold", va="center")
    text(
        ax,
        x + w - 7,
        y + h / 2,
        right,
        size=6.3,
        style="italic",
        color=S.INK_2,
        ha="right",
        va="center",
    )


def plot_household_taxonomy():
    """The household activity taxonomy: five core activities (A to E) and ten categories.

    A and B sit on the top row with paid work (excluded) between them, D and C on the
    bottom row, and E between the rows; arrows run B -> C -> D -> A, and dotted lines tie
    E to the other activities. The boxes are measured first to size the canvas.

    Returns:
        The matplotlib Figure.
    """
    side_w = 172.0
    xl, xr = 6.0, W - 6.0 - side_w
    arrow_l, arrow_r = xl + side_w / 2, xr + side_w / 2  # D->A and B->C arrows
    e_x0, e_x1 = (
        arrow_l + 14,
        arrow_r - 14,
    )  # E sits between the rows, inside the arrows
    hA = function_box(None, "A", 0, 0, side_w, draw=False)
    hB = function_box(None, "B", 0, 0, side_w, draw=False)
    hC = function_box(None, "C", 0, 0, side_w, draw=False)
    hD = function_box(None, "D", 0, 0, side_w, draw=False)
    hE = function_box(None, "E", 0, 0, e_x1 - e_x0, draw=False)

    top = 0.5
    row1 = top + 15 + 9
    e_y = row1 + max(hA, hB) + 14
    row2 = e_y + hE + 14
    height = row2 + max(hC, hD) + 8
    fig, ax = canvas(height)

    # --- individual's economic lifecycle ---------------------------------------
    box(ax, 0.5, top, W - 1, height - top - 0.5, edge=S.INK, lw=0.7)
    section_header(
        ax,
        0.5,
        top,
        W - 1,
        "Individual\u2019s economic lifecycle: five core household activities "
        "(A\u2013E), refined into ten household activity categories",
        "",
    )
    function_box(ax, "A", xl, row1, side_w)
    function_box(ax, "B", xr, row1, side_w)
    function_box(ax, "E", e_x0, e_y, e_x1 - e_x0)
    function_box(ax, "D", xl, row2, side_w)
    function_box(ax, "C", xr, row2, side_w)

    # paid work (excluded) between A and B
    m0, m1 = xl + side_w + 7, xr - 7
    pw_y = row1 + 22
    box(ax, m0, pw_y, m1 - m0, 32, fill="white", edge=S.INK_3, lw=0.6, ls=(0, (2.5, 2)))
    mx = (m0 + m1) / 2
    text(
        ax,
        mx,
        pw_y + 4.5,
        "Paid work yields income",
        size=6.0,
        weight="bold",
        ha="center",
    )
    text(
        ax,
        mx,
        pw_y + 12.5,
        "(worker channel, Section 2.1;",
        size=5.6,
        color=S.INK_2,
        ha="center",
    )
    text(
        ax,
        mx,
        pw_y + 20,
        "excluded here)",
        size=5.6,
        color=S.INK_2,
        style="italic",
        ha="center",
    )
    arrow(ax, (xl + side_w, pw_y + 16), (m0, pw_y + 16))
    arrow(ax, (m1, pw_y + 16), (xr, pw_y + 16))
    # narrative arrows B -> C -> D -> A
    arrow(ax, (arrow_r, row1 + hB), (arrow_r, row2))
    c_mid = row2 + 24
    arrow(ax, (xr, c_mid), (xl + side_w, c_mid))
    arrow(ax, (arrow_l, row2), (arrow_l, row1 + hA))
    # E touches every function (dotted)
    dot = dict(color=S.INK_3, lw=0.7, ls=(0, (1.5, 1.8)))
    for xx in (e_x0 + 24, e_x1 - 24):
        top_box = row1 + (hA if xx < W / 2 else hB)
        ax.plot([xx, xx], [top_box, e_y], **dot)
        ax.plot([xx, xx], [e_y + hE, row2], **dot)
    return fig


# ---------------------------------------------------------------------------
# Survey structure
# ---------------------------------------------------------------------------
RESP_FILL, RESP_EDGE, RESP_INK = "#EEF6FC", S.BLUE, S.BLUE
DOM_FILL, DOM_EDGE, DOM_INK = "#FBF1FE", S.MAGENTA, S.PURPLE


def tag(ax, x, y, s, color):
    """Draw a small bold uppercase label.

    Args:
        ax: The axes from canvas.
        x: The label's left edge, in points.
        y: The label's top, in points from the top.
        s: The label text (drawn uppercase).
        color: The text color.
    """
    text(ax, x, y, s.upper(), size=6.3, weight="bold", color=color)


def plot_survey_structure():
    """The survey structure: the questionnaire's modules and its measurement structure.

    Panel A is the sequence of modules; panel B shows what is asked once per respondent
    (most-used chatbot, overall effects) and what is repeated for each selected household
    activity category (usefulness, substitution, relative usefulness).

    Returns:
        The matplotlib Figure.
    """
    height = 282.0
    fig, ax = canvas(height)
    text(ax, 0.5, 0, "A", size=S.SIZE["panel"], weight="bold")
    text(ax, 12, 0, "Questionnaire sequence", size=S.SIZE["panel"], weight="bold")
    modules = [
        (
            "Modules 1–3",
            ["Consent and screening", "Demographics", "Views on AI chatbots"],
        ),
        ("Modules 4–5", ["Chatbot adoption", "Usage intensity"]),
        (
            "Modules 6–8",
            ["Primary chatbot", "Work and household use", "Household activities"],
        ),
        ("Modules 9–10", ["Perceived effects", "Survey feedback"]),
    ]
    gap, y0, h = 14.0, 16.0, 54.0
    bw = (W - 1 - 3 * gap) / 4
    for i, (head, body) in enumerate(modules):
        x = i * (bw + gap)
        box(ax, x, y0, bw, h, fill="#F3F3F3")
        text(ax, x + 7, y0 + 7, head, size=7.3, weight="bold")
        for k, line in enumerate(body):
            text(ax, x + 7, y0 + 19 + k * 9, line, size=6.8, color=S.INK_2)
        if i < 3:
            arrow(ax, (x + bw + 1.5, y0 + h / 2), (x + bw + gap - 1.5, y0 + h / 2))

    yb = 86.0
    text(ax, 0, yb, "B", size=S.SIZE["panel"], weight="bold")
    text(ax, 12, yb, "Measurement structure", size=S.SIZE["panel"], weight="bold")

    # respondent-level: most-used chatbot
    x1, w1, y1, h1 = 0.0, 128.0, 102.0, 62.0
    box(ax, x1, y1, w1, h1, fill=RESP_FILL, edge=RESP_EDGE, lw=0.8)
    tag(ax, x1 + 7, y1 + 7, "One per respondent", RESP_INK)
    text(ax, x1 + 7, y1 + 19, "Most-used chatbot", size=7.3, weight="bold")
    text(ax, x1 + 7, y1 + 31, "ChatGPT, Claude, Gemini,", size=6.8, color=S.INK_2)
    text(ax, x1 + 7, y1 + 40, "Meta AI, Grok, or a write-in", size=6.8, color=S.INK_2)

    # household activities
    x2, w2 = 168.0, 142.0
    box(ax, x2, y1, w2, h1, fill=DOM_FILL, edge=DOM_EDGE, lw=0.8)
    tag(ax, x2 + 7, y1 + 7, "Household activities", DOM_INK)
    text(ax, x2 + 7, y1 + 19, "Select from 10 categories", size=7.3, weight="bold")
    text(ax, x2 + 7, y1 + 31, "Unselected categories do not", size=6.8, color=S.INK_2)
    text(ax, x2 + 7, y1 + 40, "trigger category follow-ups.", size=6.8, color=S.INK_2)
    arrow(ax, (x1 + w1, y1 + h1 / 2), (x2, y1 + h1 / 2))

    # once per respondent: overall effects
    y3, h3 = 190.0, 90.0
    box(ax, x1, y3, w1, h3, fill=RESP_FILL, edge=RESP_EDGE, lw=0.8)
    tag(ax, x1 + 7, y3 + 7, "Once per respondent", RESP_INK)
    text(ax, x1 + 7, y3 + 19, "Overall reported effects", size=7.3, weight="bold")
    for k, line in enumerate(["8 positive effects", "11 negative effects"]):
        text(ax, x1 + 7, y3 + 32 + k * 9, line, size=6.8, color=S.INK_2)
    for k, line in enumerate(
        ["Open-ended most important", "positive and negative effect"]
    ):
        text(ax, x1 + 7, y3 + 57 + k * 9, line, size=6.8, color=S.INK_2)
    arrow(ax, (x1 + w1 / 2, y1 + h1), (x1 + w1 / 2, y3))
    text(
        ax,
        x1 + w1 / 2 + 5,
        (y1 + h1 + y3) / 2 - 3,
        "Same chatbot",
        size=6.0,
        color=S.INK_2,
    )

    # repeated for each selected category
    x4, w4 = 150.0, W - 150.5
    box(ax, x4, y3, w4, h3, fill=DOM_FILL, edge=DOM_EDGE, lw=0.8)
    tag(ax, x4 + 7, y3 + 7, "Repeated for each selected category", DOM_INK)
    xm = x2 + w2 / 2
    arrow(ax, (xm, y1 + h1), (xm, y3))
    text(
        ax,
        xm + 5,
        (y1 + h1 + y3) / 2 - 3,
        "Selected categories only",
        size=6.0,
        color=S.INK_2,
    )
    inner = [
        ("Usefulness", ["How useful is the", "chatbot for this", "activity?"]),
        (
            "Substitution",
            ["Which alternatives,", "if any, does the", "chatbot replace?"],
        ),
        (
            "Relative usefulness",
            ["How useful is it", "relative to those", "alternatives?"],
        ),
    ]
    ig = 9.0
    iw = (w4 - 14 - 2 * ig) / 3
    for k, (head, body) in enumerate(inner):
        ix = x4 + 7 + k * (iw + ig)
        box(ax, ix, y3 + 20, iw, h3 - 27, fill="white", edge=DOM_EDGE, lw=0.6)
        text(ax, ix + 6, y3 + 26, head, size=7.0, weight="bold")
        for j, line in enumerate(body):
            text(ax, ix + 6, y3 + 39 + j * 8.6, line, size=6.6, color=S.INK_2)
    return fig


FIGURES = [
    ("fig01_household_taxonomy", plot_household_taxonomy),
    ("fig02_survey_structure", plot_survey_structure),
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
