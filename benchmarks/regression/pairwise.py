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
"""Pairwise tests of the EvoDAG regression configurations.

    python benchmarks/regression/pairwise.py
    python benchmarks/regression/pairwise.py --output pairwise.md --repeats 1

Added to choose the regression default (a review of issues #107 and #108).
Reads the stored results of ``run.py`` and runs nothing. The data are the
test RMSE of every configuration of ``configs.py`` on every dataset, the mean
over the folds of the first ``--repeats`` repeats (1 by default, the scope of
the campaign) as ``summary.py`` computes it, on the datasets where every
configuration has a result. Three parts, in Markdown:

1. Wilcoxon signed-rank tests (``scipy.stats.wilcoxon``, two-sided,
   ``zero_method="wilcox"``, the default method) on the paired per-dataset
   RMSEs of every pair of configurations, with the median ratio of the RMSEs,
   the datasets where each one is lower, the raw p-value and the p-value
   adjusted with Holm's step-down procedure over all the pairs. A pair whose
   RMSEs are equal on every dataset is not tested: its p-value is taken as 1.
2. The Nemenyi critical difference of the average ranks (Demšar 2006) and the
   configurations within it of the best one. The ranks are those of
   ``summary.py`` (1 plus the number of strictly lower RMSEs).
3. The pairs among ``default`` and the three best configurations by average
   rank, and whether the best one is significantly better than ``default``
   and than the second and the third.

scipy is optional: without it the Wilcoxon tests and the third part are
replaced by a sentence, and the ranks and the critical difference are still
printed.
"""
import argparse
import importlib.util
import itertools
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

ALPHA = 0.05
DEFAULT = "default"
TOP = 3

# Critical values q_alpha of the two-tailed Nemenyi test at alpha = 0.05 for
# k classifiers: the studentized range statistic divided by sqrt(2). Demšar,
# "Statistical Comparisons of Classifiers over Multiple Data Sets", JMLR 7:1-30
# (2006), Table 5(a).
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
               8: 3.031, 9: 3.102, 10: 3.164}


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


summary = _load("regression_summary", HERE / "summary.py")
configs = summary.configs
runner = summary.runner


# -- statistics ------------------------------------------------------------

def holm(pvalues):
    """Holm's step-down adjustment of ``pvalues`` (in their order): the
    ``i``-th smallest p-value times ``m - i`` (``i`` from 0), made
    non-decreasing by a running maximum and capped at 1."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    if m == 0:
        return p
    order = np.argsort(p, kind="stable")
    scaled = (m - np.arange(m)) * p[order]
    adjusted = np.minimum(np.maximum.accumulate(scaled), 1.0)
    out = np.empty(m)
    out[order] = adjusted
    return out


def nemenyi_cd(k, n, q=None):
    """Critical difference ``q_alpha * sqrt(k (k + 1) / (6 n))`` of ``k``
    systems over ``n`` datasets at alpha 0.05, or ``None`` when ``k`` is not
    in the table (2 to 10) or ``n`` is 0."""
    if q is None:
        q = NEMENYI_Q05.get(k)
    if q is None or n < 1:
        return None
    return q * math.sqrt(k * (k + 1) / (6.0 * n))


def load_wilcoxon():
    "``scipy.stats.wilcoxon``, or ``None`` when scipy is not installed"
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return None
    return wilcoxon


def compare_pair(a, b, wilcoxon):
    """The comparison of two paired arrays of RMSE: ``ratio`` (median of
    a/b), ``wins`` (a < b), ``losses`` (a > b), ``p`` (raw p-value, 1 when
    every difference is 0) and ``tested`` (False in that case)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    result = dict(ratio=float(np.median(a / b)), wins=int(np.sum(a < b)),
                  losses=int(np.sum(a > b)))
    if not np.any(a != b):
        result.update(p=1.0, tested=False)
        return result
    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    result.update(p=float(res.pvalue), tested=True)
    return result


def pairwise(table, systems, datasets, wilcoxon):
    """``{(a, b): comparison}`` for every pair of ``systems`` in their order
    (``a`` before ``b``), with ``holm`` and ``significant`` (Holm p < 0.05)
    added to each comparison."""
    pairs = list(itertools.combinations(systems, 2))
    out = {}
    for a, b in pairs:
        out[(a, b)] = compare_pair([table[d][a] for d in datasets],
                                   [table[d][b] for d in datasets], wilcoxon)
    adjusted = holm([out[p]["p"] for p in pairs])
    for pair, value in zip(pairs, adjusted):
        out[pair]["holm"] = float(value)
        out[pair]["significant"] = bool(value < ALPHA)
    return out


def lookup(results, a, b):
    """The comparison of ``a`` against ``b`` (ratio a/b, wins of a), whatever
    the order in which the pair was tested"""
    if (a, b) in results:
        return results[(a, b)]
    other = results[(b, a)]
    return dict(other, ratio=1.0 / other["ratio"] if other["ratio"] else
                float("inf"), wins=other["losses"], losses=other["wins"])


def better(results, a, b):
    "Whether ``a`` is significantly better than ``b`` (Holm, median ratio)"
    c = lookup(results, a, b)
    return c["significant"] and c["ratio"] < 1


# -- Markdown --------------------------------------------------------------

def fmt_p(p):
    """A p-value, with four significant digits so that one just below 0.05
    is not printed as 0.05"""
    return "%.4g" % p


def pair_rows(results, pairs):
    "Rows of the pairs table for ``pairs`` (a, b)"
    rows = []
    for a, b in pairs:
        c = lookup(results, a, b)
        rows.append(["%s vs %s" % (a, b), "%.4f" % c["ratio"],
                     str(c["wins"]), str(c["losses"]),
                     fmt_p(c["p"]) + ("" if c["tested"] else " (no test)"),
                     fmt_p(c["holm"]), "yes" if c["significant"] else "no"])
    return rows


PAIR_HEADER = ["pair (a vs b)", "median RMSE ratio a / b", "datasets a < b",
               "datasets a > b", "p", "Holm p", "significant"]


def markdown_table(header, rows):
    "A Markdown table, the first column left-aligned"
    return summary.markdown_table(header, rows)


def word(flag):
    "yes or no"
    return "yes" if flag else "no"


def recommendation(results, ordered):
    """The statements on the best configuration against ``default`` and the
    second and third"""
    best = ordered[0]
    lines = []
    if best == DEFAULT:
        lines.append("The best configuration by average rank is `default` "
                     "itself.")
    else:
        c = lookup(results, best, DEFAULT)
        lines.append(
            "Is the best configuration, `%s`, significantly better than "
            "`default` (Holm p < %.2g and median ratio < 1)? %s (Holm p %s, "
            "median ratio %.4f, lower RMSE on %d datasets and higher on %d)."
            % (best, ALPHA, word(better(results, best, DEFAULT)),
               fmt_p(c["holm"]), c["ratio"], c["wins"], c["losses"]))
    for other in ordered[1:TOP]:
        c = lookup(results, best, other)
        if better(results, best, other):
            verdict = "significantly better"
        elif better(results, other, best):
            verdict = "significantly worse"
        else:
            verdict = "statistically tied"
        lines.append("`%s` against `%s`: %s (Holm p %s, median ratio %.4f)."
                     % (best, other, verdict, fmt_p(c["holm"]), c["ratio"]))
    beat = [s for s in ordered if s != DEFAULT
            and better(results, s, DEFAULT)]
    lines.append("Configurations significantly better than `default`: %s."
                 % (", ".join("`%s`" % s for s in beat) if beat else "none"))
    worse = [s for s in ordered if s != DEFAULT
             and better(results, DEFAULT, s)]
    lines.append("Configurations significantly worse than `default`: %s."
                 % (", ".join("`%s`" % s for s in worse) if worse else "none"))
    return lines


def analyse(base, repeats=1, quick=False):
    "The Markdown of the pairwise analysis"
    manifest = summary.read_manifest(base)
    datasets = list(manifest)
    datasets += [d for d in summary.found_datasets(base, quick)
                 if d not in datasets]
    systems = list(configs.CONFIGS)
    table = summary.collect(base, manifest, datasets, systems, quick,
                            repeats)["rmse"]
    averages, complete = summary.average_ranks(table, systems, False)
    n, k = len(complete), len(systems)
    position = {s: i for i, s in enumerate(systems)}
    ordered = sorted(systems, key=lambda s: (
        averages[s] is None, averages[s] or 0, position[s]))
    incomplete = [d for d in datasets if d not in complete]
    scope = ("the first %d repeat%s" % (repeats, "" if repeats == 1 else "s")
             if repeats is not None else "every repeat")
    out = ["# Pairwise tests of the regression configurations", "",
           "Test RMSE of the %d EvoDAG configurations: the mean over the "
           "folds of %s of each OpenML task, on the %d datasets where every "
           "configuration has a result%s." % (
               k, scope, n, "; incomplete: " + ", ".join(incomplete)
               if incomplete else "")]
    # -- Nemenyi
    cd = nemenyi_cd(k, n)
    out += ["", "## Average ranks and the Nemenyi critical difference", ""]
    if n == 0:
        out.append("No dataset has a result of every configuration.")
        return "\n".join(out) + "\n"
    best_rank = averages[ordered[0]]
    rows = [[s, "%.2f" % averages[s], "%.2f" % (averages[s] - best_rank),
             "-" if cd is None else word(averages[s] - best_rank <= cd)]
            for s in ordered]
    out.append(markdown_table(["configuration", "average rank",
                               "difference with the best",
                               "within CD of the best"], rows))
    if cd is None:
        out += ["", "Nemenyi critical difference: not computed (k = %d is "
                "outside the table of Demšar 2006, 2 to 10)." % k]
    else:
        within = [s for s in ordered if averages[s] - best_rank <= cd]
        out += ["", "Nemenyi critical difference at alpha %.2g (k = %d, "
                "N = %d, q = %.3f): CD = %.2f. Within CD of the best (`%s`, "
                "%.2f): %s." % (ALPHA, k, n, NEMENYI_Q05[k], cd, ordered[0],
                                best_rank,
                                ", ".join("`%s`" % s for s in within))]
    # -- Wilcoxon
    wilcoxon = load_wilcoxon()
    out += ["", "## Wilcoxon signed-rank tests with Holm's correction", ""]
    if wilcoxon is None:
        out.append("The Wilcoxon tests are not computed because scipy is not "
                   "installed.")
        return "\n".join(out) + "\n"
    if n < 2 or k < 2:
        out.append("The Wilcoxon tests need at least 2 configurations and 2 "
                   "complete datasets.")
        return "\n".join(out) + "\n"
    results = pairwise(table, ordered, complete, wilcoxon)
    tested = sum(1 for c in results.values() if c["tested"])
    out += ["%d pairs over %d datasets (%d tested; a pair equal on every "
            "dataset is not tested and has p = 1). In each pair `a` has the "
            "better average rank; the ratio is the median over the datasets "
            "of the RMSE of `a` divided by that of `b`, and a pair is "
            "significant when its Holm p-value is below %.2g."
            % (len(results), n, tested, ALPHA), "",
            markdown_table(PAIR_HEADER, pair_rows(results, list(results)))]
    # -- recommendation
    focus = ordered[:TOP] + ([DEFAULT] if DEFAULT in systems
                             and DEFAULT not in ordered[:TOP] else [])
    focus_pairs = [p for p in results if p[0] in focus and p[1] in focus]
    out += ["", "## `default` and the best three configurations", "",
            "Configurations: %s." % ", ".join(
                "`%s` (%.2f)" % (s, averages[s]) for s in focus), "",
            markdown_table(PAIR_HEADER, pair_rows(results, focus_pairs)), ""]
    out += ["- " + line for line in recommendation(results, ordered)] \
        if DEFAULT in systems else []
    return "\n".join(out) + "\n"


# -- command line ----------------------------------------------------------

def main(argv=None):
    "Command line; returns the exit status"
    parser = argparse.ArgumentParser(
        description="Pairwise tests of the regression configurations.")
    parser.add_argument("--repeats", type=int, metavar="N", default=1,
                        help="use only the first N repeats of each task "
                        "(default 1)")
    parser.add_argument("--output", help="write the Markdown to this file")
    parser.add_argument("--root", help="experiments directory (default: "
                        "$%s or <repository>/experiments); the files are in "
                        "its regression subdirectory" % runner.ENV_ROOT)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    text = analyse(runner.resolve_base(args.root), args.repeats)
    if args.output:
        Path(args.output).write_text(text, encoding="utf8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
