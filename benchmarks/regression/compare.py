# Copyright 2024 Mario Graff Guerrero

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compare EvoDAG in classification and in regression.

    python benchmarks/regression/compare.py
    python benchmarks/regression/compare.py --output compare.md --repeats 1

Reads the stored results of the classification experiments
(``benchmarks/ecj2022/``, macro-F1, ``<experiments>/results/``) and of the
regression experiments (this directory, test RMSE,
``<experiments>/regression/results/``) and runs nothing. Two analyses:

1. EvoDAG against the same competitors: on each task, the EvoDAG
   configurations that exist in both tasks and the scikit-learn algorithms
   that have a counterpart in both (``CLASSIFIER_COUNTERPARTS`` of
   ``configs.py``) are ranked among themselves on every dataset, and the
   average ranks over the datasets where all of them have a result are put
   side by side.
2. The shared configurations: the same, with the shared configurations only,
   and Spearman's rho and Kendall's tau-b between the two orderings of their
   average ranks.

The rank rule is that of both summaries: 1 plus the number of strictly better
systems (higher macro-F1, lower RMSE). The Friedman p-values and the p-values
of the correlations need scipy; the correlations themselves are computed with
NumPy.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ECJ = HERE.parent / "ecj2022"


def _load(name, path):
    "A script loaded by path once, as the module ``name``"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


# the regression scripts load their siblings under unique names; the ecj2022
# summary imports its own ``configs`` and ``run`` from its directory
summary = _load("regression_summary", HERE / "summary.py")
configs = summary.configs
runner = summary.runner
ecj_summary = _load("ecj2022_summary", ECJ / "summary.py")
ecj_configs = ecj_summary.configs
ecj_runner = ecj_summary.runner


# -- the shared systems ----------------------------------------------------

def shared_configs(regression=None, classification=None):
    """The EvoDAG configurations of both tasks, in the order of the
    regression ones"""
    regression = list(configs.CONFIGS if regression is None else regression)
    classification = set(ecj_configs.CONFIGS if classification is None
                         else classification)
    return [c for c in regression if c in classification]


def pair_label(classifier, regressor):
    "The neutral name of a pair: ``Regressor / Classifier`` when they differ"
    if classifier == regressor:
        return regressor
    return "%s / %s" % (regressor, classifier)


def common_pairs(counterparts=None):
    """``(label, classifier, regressor)`` of the classifiers that have a
    regressor, in the order of ``counterparts``"""
    counterparts = (configs.CLASSIFIER_COUNTERPARTS if counterparts is None
                    else counterparts)
    return [(pair_label(c, r), c, r) for c, r in counterparts.items()
            if r is not None]


# -- statistics ------------------------------------------------------------

def average_ranks(table, systems, higher_is_better):
    """``(averages, complete)``: the average rank of each system over the
    datasets where all of them have a number, ranking among ``systems``
    only"""
    sub = {d: {s: row.get(s) for s in systems} for d, row in table.items()}
    return summary.average_ranks(sub, systems, higher_is_better)


def friedman(table, systems, datasets):
    "Text of the Friedman p-value, as the summaries print it"
    sub = {d: {s: table[d][s] for s in systems} for d in datasets}
    return summary.friedman_pvalue(sub, systems, datasets)


def midranks(values):
    "Ranks 1..n of ``values``, ties getting the mean of their positions"
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values))
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def spearman(x, y):
    "Spearman's rho: Pearson's correlation of the mid-ranks"
    rx, ry = midranks(x), midranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denominator = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denominator) if denominator else None


def kendall_tau_b(x, y):
    "Kendall's tau-b, which corrects for ties in either variable"
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    i, j = np.triu_indices(len(x), k=1)
    dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
    n0 = len(i)
    n1 = int(np.sum(dx == 0))
    n2 = int(np.sum(dy == 0))
    denominator = np.sqrt(float(n0 - n1) * float(n0 - n2))
    if not denominator:
        return None
    return float(np.sum(dx * dy) / denominator)


def correlation_pvalues(x, y):
    "Text with the p-values of scipy's spearmanr and kendalltau"
    try:
        from scipy.stats import kendalltau, spearmanr
    except ImportError:
        return "p-values not computed (scipy is not installed)"
    return "p-values: Spearman %.3g, Kendall %.3g" % (
        spearmanr(x, y).pvalue, kendalltau(x, y).pvalue)


# -- reading the results ---------------------------------------------------

def classification_table(root):
    """``(table, datasets)``: macro-F1 by dataset and system (the names of
    ``benchmarks/ecj2022/``), with the rules of its summary"""
    datasets = list(ecj_summary.dataset_order(root))
    results = ecj_runner.results_dir(root)
    if results.exists():
        datasets += sorted(p.name for p in results.iterdir()
                           if p.is_dir() and p.name not in datasets)
    systems = list(ecj_configs.CONFIGS) + list(ecj_configs.SKLEARN_NAMES)
    f1, _ = ecj_summary.collect(root, datasets, systems)
    return f1, datasets


def regression_table(base, repeats=1):
    """``(table, datasets)``: test RMSE by dataset and system, the mean over
    the folds of the first ``repeats`` repeats, with the rules of the
    regression summary"""
    manifest = summary.read_manifest(base)
    datasets = list(manifest)
    datasets += [d for d in summary.found_datasets(base) if d not in datasets]
    systems = list(configs.CONFIGS) + list(configs.SKLEARN_NAMES)
    tables = summary.collect(base, manifest, datasets, systems,
                             repeats=repeats)
    return tables["rmse"], datasets


def relabel(table, names):
    "The table with the columns ``names`` (original -> label) only"
    return {d: {label: row.get(original) for original, label in names.items()}
            for d, row in table.items()}


# -- the analyses ----------------------------------------------------------

def fmt(value, pattern="%.2f"):
    return "-" if value is None else pattern % value


def analysis_competitors(cls, reg, shared, pairs):
    """Markdown of the first analysis; ``cls`` and ``reg`` are tables whose
    columns are the shared configurations and the pair labels"""
    systems = list(shared) + [label for label, _, _ in pairs]
    cls_avg, cls_complete = average_ranks(cls, systems, True)
    reg_avg, reg_complete = average_ranks(reg, systems, False)

    def key(s):
        both = [v for v in (cls_avg[s], reg_avg[s]) if v is not None]
        return (not both, np.mean(both) if both else 0, systems.index(s))
    rows = []
    for s in sorted(systems, key=key):
        diff = (None if cls_avg[s] is None or reg_avg[s] is None
                else reg_avg[s] - cls_avg[s])
        rows.append([s, "EvoDAG" if s in shared else "scikit-learn",
                     fmt(cls_avg[s]), fmt(reg_avg[s]), fmt(diff, "%+.2f")])
    out = ["## EvoDAG against the same competitors", "",
           "The %d EvoDAG configurations of both tasks and the %d "
           "scikit-learn algorithms with a counterpart in both, ranked among "
           "these %d systems only on every dataset (macro-F1 in "
           "classification, test RMSE in regression). Average ranks over the "
           "%d classification datasets and the %d regression datasets where "
           "all of them have a result; the difference is regression minus "
           "classification; sorted by the mean of the two ranks."
           % (len(shared), len(pairs), len(systems), len(cls_complete),
              len(reg_complete)), "",
           ecj_summary.markdown_table(
               ["system", "kind", "classification average rank",
                "regression average rank", "difference"], rows), "",
           "Friedman test p-value: classification %s; regression %s."
           % (friedman(cls, systems, cls_complete),
              friedman(reg, systems, reg_complete))]
    rows = []
    for task, averages in (("classification", cls_avg),
                           ("regression", reg_avg)):
        known = [s for s in systems if averages[s] is not None]
        if not known:
            rows.append([task, "-", "-", "-", "-"])
            continue
        ordered = sorted(known, key=lambda s: (averages[s],
                                               systems.index(s)))
        best = [s for s in ordered if s in shared][0]
        above = [s for s in ordered
                 if s not in shared and averages[s] < averages[best]]
        rows.append([task, best, fmt(averages[best]),
                     "%d of %d" % (ordered.index(best) + 1, len(ordered)),
                     "%d (%s)" % (len(above), ", ".join(above))
                     if above else "0"])
    out += ["", "The best EvoDAG configuration of each task, its place "
            "among the %d systems in the order of the average ranks, and "
            "the common algorithms with a lower (better) average rank."
            % len(systems), "",
            ecj_summary.markdown_table(
                ["task", "best EvoDAG configuration", "average rank",
                 "place", "common algorithms above it"], rows)]
    return "\n".join(out), cls_avg, reg_avg


def analysis_configurations(cls, reg, shared):
    "Markdown of the second analysis"
    cls_avg, cls_complete = average_ranks(cls, shared, True)
    reg_avg, reg_complete = average_ranks(reg, shared, False)
    rows = [[c, fmt(cls_avg[c]), fmt(reg_avg[c])] for c in shared]
    out = ["## The shared configurations", "",
           "The %d configurations of both tasks ranked among themselves on "
           "every dataset; average ranks over the %d classification datasets "
           "and the %d regression datasets where all of them have a result."
           % (len(shared), len(cls_complete), len(reg_complete)), "",
           ecj_summary.markdown_table(
               ["configuration", "classification average rank",
                "regression average rank"], rows), "",
           "Friedman test p-value: classification %s; regression %s."
           % (friedman(cls, shared, cls_complete),
              friedman(reg, shared, reg_complete))]
    if all(cls_avg[c] is not None and reg_avg[c] is not None
           for c in shared) and len(shared) > 2:
        x = [cls_avg[c] for c in shared]
        y = [reg_avg[c] for c in shared]
        rho, tau = spearman(x, y), kendall_tau_b(x, y)
        out += ["", "Agreement of the two orderings of the average ranks: "
                "Spearman's rho %s, Kendall's tau-b %s (%s)."
                % (fmt(rho, "%.3f"), fmt(tau, "%.3f"),
                   correlation_pvalues(x, y))]
    else:
        out += ["", "The correlations between the two orderings are not "
                "computed: a task has no complete dataset."]
    return "\n".join(out)


def compare(root=None, repeats=1):
    "The Markdown of both analyses"
    root = ecj_runner.resolve_root(root)
    base = runner.resolve_base(str(root))
    shared = shared_configs()
    pairs = common_pairs()
    cls_raw, _ = classification_table(root)
    reg_raw, _ = regression_table(base, repeats)
    cls = relabel(cls_raw, {**{c: c for c in shared},
                            **{c: label for label, c, _ in pairs}})
    reg = relabel(reg_raw, {**{c: c for c in shared},
                            **{r: label for label, _, r in pairs}})
    left_out = [c for c in configs.CONFIGS if c not in shared]
    out = ["# EvoDAG in classification and in regression", "",
           "Classification: the experiments of `benchmarks/ecj2022/` "
           "(macro-F1). Regression: the experiments of "
           "`benchmarks/regression/` (test RMSE, mean over the folds of %s). "
           "The ranks compare positions, not scores: the datasets, the "
           "metrics and the protocols differ." % (
               "repeat 0" if repeats == 1
               else "the first %d repeats" % repeats)]
    if left_out:
        out += ["", "Left out of the comparison because classification has "
                "no counterpart: %s." % ", ".join("`%s`" % c
                                                  for c in left_out)]
    text, _, _ = analysis_competitors(cls, reg, shared, pairs)
    out += ["", text, "", analysis_configurations(cls, reg, shared)]
    return "\n".join(out) + "\n"


def main(argv=None):
    "Command line; returns the exit status"
    parser = argparse.ArgumentParser(
        description="Compare EvoDAG in classification and in regression.")
    parser.add_argument("--repeats", type=int, default=1, metavar="N",
                        help="regression: expect the first N repeats of each "
                             "task (default 1)")
    parser.add_argument("--output", help="write the Markdown to this file")
    parser.add_argument("--root", help="experiments directory (default: "
                        "$%s or <repository>/experiments); the regression "
                        "results are in its regression subdirectory"
                        % runner.ENV_ROOT)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    text = compare(args.root, args.repeats)
    if args.output:
        Path(args.output).write_text(text, encoding="utf8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
