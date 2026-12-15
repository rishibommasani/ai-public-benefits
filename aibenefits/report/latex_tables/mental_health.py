"""EMH use: LaTeX booktabs tables of the logistic regression, McNemar and co-occurrence results.

Every number comes from outputs/results/mental_health/, written by
aibenefits/analysis/mental_health/run_mental_health.py. Tables go to
outputs/latex_tables/mental_health/. Labels shared with the figures are imported from
figures/mental_health.py.

There is one predictor table for EMH use and one for each EMH positive and negative
effect, each with the nested specifications of composite_index without the EMH category:
(1) demographics and chatbot (plus EMH use for the effect outcomes), (2) adding usage, (3)
adding the other household activity categories. Each model has the adjusted odds ratio
with its 95% CI (robust sandwich SEs), and (3) also the BH-adjusted q of the covariate's
joint Wald test, on the covariate's row (its header row for a categorical covariate or the
categories block, whose levels show the odds ratios only). A last row gives the likelihood
ratio test of each model against the one before it, with its q (inline in (2)).

The substitute-pairs table has one row per pair of things EMH users did before
chatbots, with each option's share, the difference, the discordant counts and
the BH-adjusted q of the exact McNemar test. The substitute-domain table
compares, for each other personal-use domain, how often EMH users ticked each
substitute for EMH and for that domain (paired exact McNemar, BH-adjusted).
The benefit-harm coupling table regresses each EMH negative effect on the EMH positive
effects and the number of other (non-EMH) effects reported; the benefit-harm co-occurrence
table gives the raw share reporting each pair, in the core sample and among EMH users.

Run, from the repo root, after run_mental_health.py:
    uv run python -m aibenefits.report.latex_tables.mental_health [STEM ...]
"""

from functools import partial

from aibenefits.analysis.mental_health.data import (
    EMH_BENEFIT_COLS,
    EMH_COLS,
    EMH_HARM_COLS,
    EMH_USE_COL,
)
from aibenefits.report.figures.mental_health import (
    CATEGORIES_LABEL,
    SAMPLES,
    SHORT_DOMAIN_LABELS,
    SUBSTITUTE_ORDER,
    VARIABLE_LABELS,
    effect_name,
    option_name,
)
from aibenefits.report.utils import io, labels, latex

SECTION = "mental_health"


# ---------------------------------------------------------------- models and covariates
# Model columns, in order: model name and column header
MODELS = {"1": "(1)", "2": "(2)", "3": "(3)"}
# The model whose covariates are tested: its predictor-table columns are aOR [95% CI] and the
# covariate's joint-test q; the other models show the aOR only
TESTED_MODEL = "3"
# Covariates, in row order. A categorical one (in LEVELS) gets an italic header naming its
# reference level, with its joint-test q, and one row per level; the categories block gets a
# header and one row per category; the others get a single row
COVARIATES = [
    "age",
    "gender",
    "income",
    "education",
    "race",
    "hispanic",
    "party",
    "other_language",
    "chatbot",
    EMH_USE_COL,
    "frequency",
    "n_chatbots",
    "work_use",
    "paid",
    "categories",
]
# Level names of these tables that differ from labels.level: the chatbot model pools the
# small chatbots
TABLE_LEVEL_NAMES = {("chatbot", "Other"): "Other (Meta AI, Grok, other)"}


# ---------------------------------------------------------------- formatting helpers
def _level_label(cov, level):
    """Table label for a level of `cov`: a category's name, or the shared level name.

    Args:
        cov: The covariate.
        level: The level ("use_<key>" for a category).

    Returns:
        The label, as LaTeX.
    """
    if cov == "categories":
        return latex.label(
            labels.category(SHORT_DOMAIN_LABELS[level.removeprefix("use_")])
        )
    return latex.label(TABLE_LEVEL_NAMES.get((cov, level), labels.level(cov, level)))


def _estimable(r):
    """False for a not-estimable (perfectly separated) level.

    Args:
        r: A term row (namedtuple); a row without an estimable field counts as estimable.

    Returns:
        A bool.
    """
    return bool(getattr(r, "estimable", True))


def _effect_label(col):
    """Table label of an EMH effect column: its figure name.

    Args:
        col: An EMH effect column name.

    Returns:
        The label, as LaTeX.
    """
    return latex.label(effect_name(col))


def _option_label(option):
    """Table label of a substitute option: its figure name.

    Args:
        option: A substitute option as the results CSVs write it (its key or its label).

    Returns:
        The label, as LaTeX.
    """
    return latex.label(option_name(option))


def _estimate_header(n_columns):
    """The header row naming the two cells of each model column: aOR [95% CI] and q.

    Args:
        n_columns: The number of (aOR, q) column pairs.

    Returns:
        The LaTeX row.
    """
    return latex.row("", [r"aOR [95\% CI]", "$q$"] * n_columns)


def load_models(analysis):
    """Load the per-model logistic regression results and the tests of one analysis.

    Reads <analysis>/logreg_model_<model> for each model in MODELS (level read as text, blank for a
    0/1 covariate) and <analysis>/logreg_tests.

    Args:
        analysis: The results subfolder, e.g. "emh_predictors".

    Returns:
        A tuple ({model: results DataFrame}, the tests DataFrame).
    """
    models = {
        model: io.load(
            SECTION,
            f"{analysis}/logreg_model_{model}",
            dtype={"level": str},
        ).fillna({"level": ""})
        for model in MODELS
    }
    return models, io.load(SECTION, f"{analysis}/logreg_tests")


def _width(model):
    """The number of columns of a model in the predictor tables: aOR [95% CI], and q if tested.

    Args:
        model: A model (key of MODELS).

    Returns:
        An int.
    """
    return 2 if model == TESTED_MODEL else 1


def _predictor_cells(r, model, show_q=True):
    """The cells of a term row of model `model`: aOR [low, high], and q in the tested model.

    q is its covariate's joint-test q, or blank (`show_q` False) for a level of a categorical
    covariate, whose q is on the covariate's header row. The first cell is "not estimable" if the
    level is separated.

    Args:
        r: A term row (namedtuple) with estimate, ci_lo, ci_hi and q_joint.
        model: The model (key of MODELS).
        show_q: Fill the q cell.

    Returns:
        A list of `_width(model)` cell strings.
    """
    estimate = (
        latex.interval_cell(r.estimate, r.ci_lo, r.ci_hi)
        if _estimable(r)
        else "not estimable"
    )
    if model != TESTED_MODEL:
        return [estimate]
    return [estimate, latex.q_cell(r.q_joint) if show_q else ""]


def make_table(models, outcomes):
    """Booktabs tabular per outcome and model: aOR [95% CI], and q in the tested model.

    Args:
        models: Output of `load_models`.
        outcomes: Outcomes (values of "emh_outcome") to tabulate, in column order.

    Returns:
        The table's LaTeX lines.
    """
    models, tests = models
    columns = [(o, model) for o in outcomes for model in MODELS]
    # (outcome, model) -> {(cov, level): row}
    cells = {
        (o, model): {
            (r.variable, r.level): r
            for r in models[model][models[model]["emh_outcome"] == o].itertuples()
        }
        for o, model in columns
    }

    header = []
    if len(outcomes) > 1:
        header += latex.spanned_header(
            [_effect_label(o) for o in outcomes], sum(map(_width, MODELS))
        )
    header += latex.spanned_header(
        [MODELS[model] for _, model in columns], [_width(model) for _, model in columns]
    )
    header.append(
        latex.row(
            "",
            [
                h
                for _, model in columns
                for h in [r"aOR [95\% CI]"] + (["$q$"] if model == TESTED_MODEL else [])
            ],
        )
    )

    blocks = []
    for cov in COVARIATES:
        # Levels of cov in any column, in the order they appear in the results
        levels = list(
            dict.fromkeys(
                level for col in columns for c, level in cells[col] if c == cov
            )
        )
        if not levels:
            continue
        # A categorical covariate's rows have levels (in category order); a 0/1 one's do not
        if levels == [""]:
            row = [
                cell
                for o, model in columns
                for cell in (
                    _predictor_cells(cells[(o, model)][(cov, "")], model)
                    if (cov, "") in cells[(o, model)]
                    else [""] * _width(model)
                )
            ]
            blocks.append([latex.row(latex.label(VARIABLE_LABELS[cov]), row)])
            continue
        # Categorical (or the categories block, which has no reference): the joint-test q
        # on the header row, the levels below it
        q_cells = []
        for o, model in columns:
            rows = [r for (c, _), r in cells[(o, model)].items() if c == cov]
            q_cells += [""] * _width(model)
            if model == TESTED_MODEL and rows:
                q_cells[-1] = latex.q_cell(rows[0].q_joint)
        name = (
            CATEGORIES_LABEL
            if cov == "categories"
            else latex.reference(VARIABLE_LABELS[cov], labels.reference_level(cov))
        )
        block = [latex.row(rf"\textit{{{latex.label(name)}}}", q_cells)]
        for level in levels:
            row = [
                cell
                for o, model in columns
                for cell in (
                    _predictor_cells(
                        cells[(o, model)][(cov, level)], model, show_q=False
                    )
                    if (cov, level) in cells[(o, model)]
                    else [""] * _width(model)
                )
            ]
            block.append(latex.row(rf"\quad {_level_label(cov, level)}", row))
        blocks.append(block)

    # Likelihood ratio test of each model against the one before it, with its q: in the q column of
    # the tested model, inline in the others
    lr = tests[tests["test"] == "likelihood ratio"].set_index(["emh_outcome", "model"])
    names = list(MODELS)
    previous = dict(zip(names[1:], names))
    row = []
    for o, model in columns:
        if model not in previous:
            row += [""] * _width(model)
            continue
        r = lr.loc[(o, f"{model} vs {previous[model]}")]
        chi2 = rf"$\chi^2({int(r['df'])}) = {r['statistic']:.1f}$"
        row += (
            [chi2, latex.q_cell(r["q"])]
            if model == TESTED_MODEL
            else [f"{chi2}, {latex.p_text(r['q'], 'q')}"]
        )
    return latex.tabular(
        sum(_width(model) for _, model in columns),
        header,
        [blocks, [[latex.row("LR test vs previous column", row)]]],
    )


def table_emh_predictors():
    """Predictors of using a chatbot for emotional or mental health.

    Returns:
        The table's LaTeX lines.
    """
    return make_table(load_models("emh_predictors"), [EMH_USE_COL])


def table_effect_predictors(outcome):
    """Predictors of one EMH positive or negative effect.

    Args:
        outcome: An EMH effect column (EMH_BENEFIT_COLS or EMH_HARM_COLS).

    Returns:
        The table's LaTeX lines.
    """
    return make_table(load_models("benefit_harm_predictors"), [outcome])


def table_substitute_pairs():
    """Pairwise exact McNemar tests of what EMH users did before chatbots.

    Reads substitutes/frequency (count) and substitutes/mcnemar. Options are ordered by frequency, as in
    the substitute pairs figure, and each pair is shown with the more common option as A, so the
    difference is never negative. One block per option A.

    Returns:
        The table's LaTeX lines.
    """
    freq = io.load(SECTION, "substitutes/frequency", index_col=0)
    res = io.load(SECTION, "substitutes/mcnemar")
    options = list(freq.sort_values(by="count", ascending=False).index)
    rank = {o: i for i, o in enumerate(options)}

    # (option A, option B) -> (% A, % B, A only, B only, q), A the more common
    pairs = {}
    for r in res.itertuples(index=False):
        if rank[r.option_a] < rank[r.option_b]:
            pairs[(r.option_a, r.option_b)] = (
                r.a_pct,
                r.b_pct,
                r.a_only,
                r.b_only,
                r.q,
            )
        else:
            pairs[(r.option_b, r.option_a)] = (
                r.b_pct,
                r.a_pct,
                r.b_only,
                r.a_only,
                r.q,
            )

    header = [
        latex.row(
            "Option A",
            [
                "Option B",
                r"\% A",
                r"\% B",
                r"Diff.\ (pp)",
                "n A only",
                "n B only",
                "$q$",
            ],
        )
    ]
    blocks = []
    for a in options[:-1]:
        block = []
        for j, b in enumerate(options[rank[a] + 1 :]):
            pct_a, pct_b, a_only, b_only, q = pairs[(a, b)]
            cells = [
                _option_label(b),
                f"{pct_a:.1f}",
                f"{pct_b:.1f}",
                latex.signed(pct_a - pct_b),
                latex.count(a_only),
                latex.count(b_only),
                latex.q_cell(q),
            ]
            block.append(latex.row(_option_label(a) if j == 0 else "", cells))
        blocks.append(block)
    return latex.tabular(6, header, [blocks], label_columns=2)


def table_substitute_domain_pairs():
    """Paired exact McNemar tests of each substitute, EMH vs. each other household activity category.

    Reads substitutes/paired_emh_vs_other. One block per category (respondents using both EMH and that
    category), one row per substitute option, with the difference EMH minus the category; categories
    and options are in the order of the EMH vs. other category figure.

    Returns:
        The table's LaTeX lines.
    """
    paired = io.load(SECTION, "substitutes/paired_emh_vs_other").set_index(
        ["domain", "option"]
    )
    header = [
        latex.row(
            "Substitute option",
            [
                r"\% EMH",
                r"\% category",
                r"Diff.\ (pp)",
                "n EMH only",
                "n category only",
                "$q$",
            ],
        )
    ]
    blocks = []
    for domain, domain_label in SHORT_DOMAIN_LABELS.items():
        n = paired.loc[domain, "n"].iloc[0]
        block = [
            latex.section_header(
                latex.label(f"{labels.category(domain_label)} (n = {n})"), 7
            )
        ]
        for option in SUBSTITUTE_ORDER:
            r = paired.loc[(domain, option)]
            cells = [
                f"{r.emh_pct:.1f}",
                f"{r.other_pct:.1f}",
                latex.signed(r.emh_pct - r.other_pct),
                latex.count(r.emh_only),
                latex.count(r.other_only),
                latex.q_cell(r.q),
            ]
            block.append(latex.row(rf"\quad {_option_label(option)}", cells))
        blocks.append(block)
    return latex.tabular(6, header, [blocks])


def table_benefit_harm_coupling():
    """Adjusted odds ratio of each EMH negative effect for each EMH positive effect.

    Reads benefit_harm_coupling/logreg_added_adj_n_nonemh_effects: the model of each negative effect on
    all the positive effects plus the number of other (non-EMH) effects reported, as in the
    association figure; one aOR [95% CI] and q column per negative effect.

    Returns:
        The table's LaTeX lines.
    """
    res = io.load(SECTION, "benefit_harm_coupling/logreg_added_adj_n_nonemh_effects")
    rows = {(r.harm, r.variable): r for r in res.itertuples(index=False)}
    harms = EMH_HARM_COLS
    header = [
        *latex.spanned_header([_effect_label(h) for h in harms], 2),
        _estimate_header(len(harms)),
    ]
    benefits = [
        latex.section_header("EMH-related positive effects", 2 * len(harms) + 1)
    ]
    benefits += [
        latex.row(
            rf"\quad {_effect_label(b)}",
            [c for h in harms for c in _predictor_cells(rows[(h, b)], TESTED_MODEL)],
        )
        for b in EMH_BENEFIT_COLS
    ]
    others = [
        latex.row(
            "Number of other (non-EMH) effects reported",
            [
                c
                for h in harms
                for c in _predictor_cells(rows[(h, "n_nonemh_effects")], TESTED_MODEL)
            ],
        )
    ]
    return latex.tabular(2 * len(harms), header, [[benefits, others]])


def table_benefit_harm_cooccurrence():
    """Raw co-occurrence of each EMH positive effect with each EMH negative effect, by sample.

    Reads benefit_harm_coupling/cooccurrence<suffix> (count, pct and pct_within_benefit per
    benefit and harm) and benefit_harm_coupling/combination<suffix> (n) for each of SAMPLES:
    one section per sample, with two columns per negative effect, the % of the sample
    reporting both (with the count) and the % of the benefit's reporters.

    Returns:
        The table's LaTeX lines.
    """
    harms = EMH_HARM_COLS
    header = [
        *latex.spanned_header([_effect_label(h) for h in harms], 2),
        latex.row(
            "", [r"\% of respondents ($n$)", r"\% of benefit reporters"] * len(harms)
        ),
    ]
    blocks = []
    for suffix, label in SAMPLES.items():
        co = io.load(
            SECTION,
            f"benefit_harm_coupling/cooccurrence{suffix}",
            header=[0, 1],
            index_col=0,
        )
        n = io.load(SECTION, f"benefit_harm_coupling/combination{suffix}")["n"].iloc[0]
        block = [
            latex.section_header(
                f"{label[0].upper()}{label[1:]} ($n = {latex.count(n)}$)",
                2 * len(harms) + 1,
            )
        ]
        for b in EMH_BENEFIT_COLS:
            cells = [
                c
                for h in harms
                for c in [
                    f"{latex.number(co.loc[b, (h, 'pct')], 1)} ({latex.count(co.loc[b, (h, 'count')])})",
                    latex.number(co.loc[b, (h, "pct_within_benefit")], 1),
                ]
            ]
            block.append(latex.row(rf"\quad {_effect_label(b)}", cells))
        blocks.append(block)
    return latex.tabular(2 * len(harms), header, [blocks])


TABLES = [
    ("tab_emh_predictors", table_emh_predictors),
    *[
        (f"tab_{outcome}_predictors", partial(table_effect_predictors, outcome))
        for outcome in EMH_COLS
    ],
    ("tab_substitute_pairs", table_substitute_pairs),
    ("tab_substitute_domain_pairs", table_substitute_domain_pairs),
    ("tab_benefit_harm_coupling", table_benefit_harm_coupling),
    ("tab_benefit_harm_cooccurrence", table_benefit_harm_cooccurrence),
]


def main(argv=None):
    """Write the TABLES.

    Args:
        argv: Command-line arguments: optional table stems to make only those (None reads
            sys.argv; no stems makes all).
    """
    io.build([], argv, tables=TABLES, section=SECTION)


if __name__ == "__main__":
    main()
