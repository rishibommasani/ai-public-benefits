"""Helpers shared by the analysis sections.

Mechanics only: recoding answers, fitting and testing, and turning the results into
tables and files. Each run_* script parses its own options, loads its samples, calls these
helpers and writes its outputs (see any run_*.py's parse_args and main); the LaTeX
formatting helpers are in aibenefits/report/utils/latex.py. Analytic choices (group cut
points, reference levels, specifications) stay in each section, which passes them in
explicitly. Standard errors follow one rule across sections (stats.OLS_COV, stats.MLE_COV;
see the stats module docstring).

    recode         answers -> analysis variables: shared names, levels, dummies and the
                   recode blocks
    stats          fitting (design, fit_model: OLS, logit with the one separation rule,
                   ordinal and multinomial logit; fit_nested; r_squared), tests on a fit
                   (Wald, joint), tests on counts (contingency_test, rank_test,
                   group_comparison), BH q-values (bh, add_q), Wilson intervals,
                   standardizing and Shapley-Owen R^2. Tests used by one section only
                   (linear combinations, nested F, likelihood ratio, marginal effects,
                   McNemar, level and predictor tests) live in that section's run file.
    results        fits and tests as rows and tables with the canonical column names
                   (term_estimate, coefficient_table, fit_summary, model_tables, prefixed,
                   set_aside_note, crosstab, share_row), and the table of numbers the text
                   quotes that no results CSV holds (numbers_table)
"""
