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
"""Compare the default of each task with the same configuration with PowMul.

    python benchmarks/powmul/report.py
    python benchmarks/powmul/report.py --root experiments --output report.md

Reads the stored results and runs nothing. The pairs are the classification
default ``rnd-rnd`` against ``rnd-rnd-pow`` (``benchmarks/ecj2022/``,
macro-F1 of the test set, higher is better) and the regression default
``prs-fit`` against ``prs-fit-pow`` (``benchmarks/regression/``, test RMSE,
lower is better, and R², higher is better, each the mean over the ten folds
of repeat 0). The PowMul configurations are those of ``POWMUL_CONFIGS`` in
each ``configs.py``: the default with ``Mul`` replaced by ``PowMul`` of the
same arity.

A dataset counts only when both systems are complete: in classification a
``result.json`` of an ensemble of 30 members with ``"interface": "sklearn"``
and no error (as ``benchmarks/ecj2022/summary.py`` decides), in regression
the same for every fold of repeat 0. The other datasets are listed by name
and left out. For each task the report has the table per dataset (default,
PowMul and the difference PowMul minus default, in the order of the
datasets of the summaries), the wins, ties (exactly equal values) and losses
of PowMul, the mean and the median difference, the two-sided Wilcoxon
signed-rank test on the paired values per dataset (``zero_method="wilcox"``;
without scipy the report says so), and the training time: the median over
the datasets of the ratio of the training seconds of PowMul to those of the
default and the total CPU hours of each. The header has the date, the
commits recorded in the ``environment`` of the result files (per system) and
the number of datasets used per task. Apart from the date line the output is
the same for the same results.

The default experiments directory is ``$EVODAG_EXPERIMENTS`` or
``experiments`` at the root of the repository, as for the other scripts.
"""
import argparse
import datetime
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parent


def _regression_run():
    "``benchmarks/regression/run.py``, under the name its siblings use"
    name = "regression_run"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, BENCHMARKS / "regression" / "run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


reg_runner = _regression_run()
reg_summary = reg_runner.load_sibling("regression_summary", "summary.py")
pairwise = reg_runner.load_sibling("regression_pairwise", "pairwise.py")
reg_configs = reg_runner.configs
# the ecj2022 summary imports its own ``configs`` and ``run``; compare.py
# loads it under this name too
compare = reg_runner.load_sibling("regression_compare", "compare.py")
ecj_summary = compare.ecj_summary
ecj_configs = ecj_summary.configs
ecj_runner = ecj_summary.runner

CLASSIFICATION = ("rnd-rnd", "rnd-rnd-pow")
REGRESSION = ("prs-fit", "prs-fit-pow")
# the folds of repeat 0 when a dataset is not in the manifest
DEFAULT_FOLDS = 10
# (key, title, higher is better, format)
CLASSIFICATION_METRICS = [("macro_f1", "Macro-F1", True, "%.4f")]
REGRESSION_METRICS = [("rmse", "RMSE", False, "%.4g"),
                      ("r2", "R²", True, "%.4f")]


def load_wilcoxon():
    "``scipy.stats.wilcoxon`` or ``None`` (that of ``pairwise.py``)"
    return pairwise.load_wilcoxon()


# -- reading the results ---------------------------------------------------

def _read(path, members):
    "The result in ``path`` if it is a finished ensemble, else ``None``"
    if not ecj_runner.result_has_members(path, members):
        return None
    try:
        with open(path) as fpt:
            result = json.load(fpt)
    except (OSError, ValueError):
        return None
    if not isinstance(result, dict) or "error" in result:
        return None
    return result


def classification_datasets(root, quick=False):
    "The datasets in the order of ``benchmarks/ecj2022/summary.py``"
    datasets = list(ecj_summary.dataset_order(root))
    results = ecj_runner.results_dir(root, quick)
    if results.exists():
        datasets += sorted(p.name for p in results.iterdir()
                           if p.is_dir() and p.name not in datasets)
    return datasets


def classification_results(root, quick=False):
    """``(datasets, results)``: ``results[dataset][system]`` is a list with
    the one result of the unit, or ``None`` when it is not complete"""
    members = ecj_configs.n_members(quick)
    datasets = classification_datasets(root, quick)
    results = {}
    for dataset in datasets:
        results[dataset] = {}
        for system in CLASSIFICATION:
            path = ecj_runner.unit_dir(root, dataset, system,
                                       quick) / "result.json"
            result = _read(path, members)
            results[dataset][system] = None if result is None else [result]
    return datasets, results


def regression_datasets(base, quick=False):
    "The datasets in the order of ``benchmarks/regression/summary.py``"
    manifest = reg_summary.read_manifest(base)
    datasets = list(manifest)
    datasets += [d for d in reg_summary.found_datasets(base, quick)
                 if d not in datasets]
    return manifest, datasets


def regression_results(base, quick=False):
    """``(datasets, results)``: ``results[dataset][system]`` is the list of
    the results of the folds of repeat 0, or ``None`` when one is missing"""
    members = reg_configs.n_members(quick)
    manifest, datasets = regression_datasets(base, quick)
    results = {}
    for dataset in datasets:
        if dataset in manifest:
            folds = reg_summary.expected_folds(manifest[dataset], repeats=1)
        else:
            folds = [(0, f) for f in range(DEFAULT_FOLDS)]
        results[dataset] = {}
        for system in REGRESSION:
            found = [_read(reg_runner.unit_dir(base, dataset, system, r, f,
                                               quick) / "result.json",
                           members)
                     for r, f in folds]
            complete = bool(found) and all(x is not None for x in found)
            results[dataset][system] = found if complete else None
    return datasets, results


# -- the comparison --------------------------------------------------------

def split_complete(datasets, results, systems):
    """``(complete, incomplete)``: the datasets where both systems are
    complete, and ``(dataset, missing systems)`` for the others"""
    complete, incomplete = [], []
    for dataset in datasets:
        missing = [s for s in systems if results[dataset][s] is None]
        if missing:
            incomplete.append((dataset, missing))
        else:
            complete.append(dataset)
    return complete, incomplete


def mean_of(results, key):
    "Mean of ``key`` over the results of a unit (its folds)"
    return float(np.mean([r[key] for r in results]))


def compare_values(default, powmul, higher_is_better, wilcoxon):
    """Wins, ties and losses of PowMul, the mean and the median difference
    (PowMul minus default) and the Wilcoxon test: ``p`` is ``None`` without
    scipy or without datasets, and 1 (``tested`` False) when every
    difference is zero"""
    a = np.asarray(powmul, dtype=float)
    b = np.asarray(default, dtype=float)
    diff = a - b
    better = diff > 0 if higher_is_better else diff < 0
    worse = diff < 0 if higher_is_better else diff > 0
    out = dict(n=int(a.size), wins=int(better.sum()), ties=int((diff == 0).sum()),
               losses=int(worse.sum()), mean=None, median=None, p=None,
               tested=False, scipy=wilcoxon is not None)
    if a.size == 0:
        return out
    out.update(mean=float(diff.mean()), median=float(np.median(diff)))
    if wilcoxon is None:
        return out
    if not np.any(diff != 0):
        out.update(p=1.0)
        return out
    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    out.update(p=float(res.pvalue), tested=True)
    return out


def time_summary(results, datasets, systems):
    """The median over ``datasets`` of the ratio of the training seconds of
    the second system to those of the first (summed over the folds) and the
    total CPU hours of each"""
    seconds = {s: [sum(r["fit_seconds"] for r in results[d][s])
                   for d in datasets] for s in systems}
    default, powmul = systems
    ratios = [p / d for d, p in zip(seconds[default], seconds[powmul])
              if d > 0]
    return dict(ratio=float(np.median(ratios)) if ratios else None,
                hours={s: sum(seconds[s]) / 3600.0 for s in systems})


def commits(results, datasets, systems):
    """The distinct commits (``environment.git_commit``) of the results of
    each system, marked ``(dirty)`` when a result says ``git_dirty``"""
    out = {}
    for s in systems:
        found = set()
        for d in datasets:
            for r in results[d][s] or []:
                env = r.get("environment") or {}
                commit = str(env.get("git_commit", "unknown"))
                if env.get("git_dirty"):
                    commit += " (dirty)"
                found.add(commit)
        out[s] = sorted(found)
    return out


# -- Markdown --------------------------------------------------------------

def markdown_table(header, rows):
    "A Markdown table"
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join([":---"] + ["---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def fmt(value, pattern):
    "``-`` for ``None``"
    return "-" if value is None else pattern % value


def signed(pattern):
    "The pattern with a sign"
    return pattern.replace("%", "%+", 1)


def fmt_p(stats):
    "The p-value of the Wilcoxon test as text"
    if not stats["scipy"]:
        return "not computed (scipy is not installed)"
    if stats["p"] is None:
        return "-"
    if not stats["tested"]:
        return "1 (every difference is zero)"
    return "%.3g" % stats["p"]


def task_section(title, datasets, results, systems, metrics, wilcoxon,
                 average_note):
    "The Markdown of one task"
    default, powmul = systems
    complete, incomplete = split_complete(datasets, results, systems)
    out = ["## %s: `%s` against `%s`" % (title, powmul, default), "",
           "Datasets used: %d of %d%s." % (len(complete), len(datasets),
                                           average_note)]
    if incomplete:
        out += ["", "Incomplete datasets (left out): " + ", ".join(
            "%s (missing %s)" % (d, ", ".join("`%s`" % s for s in missing))
            for d, missing in incomplete) + "."]
    for key, name, higher, pattern in metrics:
        values = {s: [mean_of(results[d][s], key) for d in complete]
                  for s in systems}
        rows = [[d, pattern % a, pattern % b, signed(pattern) % (b - a)]
                for d, a, b in zip(complete, values[default], values[powmul])]
        stats = compare_values(values[default], values[powmul], higher,
                               wilcoxon)
        out += ["", "### %s (%s is better)" % (
            name, "higher" if higher else "lower"), ""]
        if rows:
            out += [markdown_table(["dataset", "`%s`" % default,
                                    "`%s`" % powmul, "difference"], rows), ""]
        out += ["PowMul wins %d, ties %d and loses %d of %d datasets; the "
                "difference (PowMul minus default) has mean %s and median "
                "%s; Wilcoxon signed-rank test (two-sided): p = %s."
                % (stats["wins"], stats["ties"], stats["losses"], stats["n"],
                   fmt(stats["mean"], signed(pattern)),
                   fmt(stats["median"], signed(pattern)), fmt_p(stats))]
    times = (time_summary(results, complete, systems) if complete
             else dict(ratio=None, hours={s: 0.0 for s in systems}))
    out += ["", "### Training time", "",
            "Median over the datasets of the training seconds of `%s` "
            "divided by those of `%s`: %s. Total CPU hours: `%s` %.2f, "
            "`%s` %.2f." % (powmul, default, fmt(times["ratio"], "%.3f"),
                            default, times["hours"][default], powmul,
                            times["hours"][powmul])]
    return "\n".join(out), complete


def report(root, quick=False, wilcoxon=None, today=None):
    """The Markdown report. ``wilcoxon`` is the test function (by default
    scipy's, ``None`` without scipy) and ``today`` the date of the header"""
    if wilcoxon is None:
        wilcoxon = load_wilcoxon()
    today = today or datetime.date.today().isoformat()
    root = Path(root)
    base = reg_runner.resolve_base(root)
    cls_datasets, cls_results = classification_results(root, quick)
    reg_datasets, reg_results = regression_results(base, quick)
    cls_text, cls_used = task_section(
        "Classification", cls_datasets, cls_results, CLASSIFICATION,
        CLASSIFICATION_METRICS, wilcoxon,
        "; one train/test split each, an ensemble of %d members"
        % ecj_configs.n_members(quick))
    reg_text, reg_used = task_section(
        "Regression", reg_datasets, reg_results, REGRESSION,
        REGRESSION_METRICS, wilcoxon,
        "; each value is the mean over the folds of repeat 0, an ensemble "
        "of %d members per fold" % reg_configs.n_members(quick))
    out = ["# PowMul against the defaults", "", "Date: %s." % today, "",
           "The PowMul configurations are the defaults with `Mul` replaced "
           "by `PowMul` of the same arity (20). Datasets used: %d in "
           "classification and %d in regression." % (len(cls_used),
                                                     len(reg_used))]
    if quick:
        out += ["", "These are `--quick` results: tiny parameters, not the "
                "results of the experiments."]
    out += ["", "Commits of the results:", ""]
    for results, used, systems in [(cls_results, cls_used, CLASSIFICATION),
                                   (reg_results, reg_used, REGRESSION)]:
        for system, found in commits(results, used, systems).items():
            out.append("- `%s`: %s" % (system, ", ".join(
                "`%s`" % c for c in found) if found else "none"))
    out += ["", cls_text, "", reg_text]
    return "\n".join(out) + "\n"


# -- command line ----------------------------------------------------------

def main(argv=None):
    "Command line; returns the exit status"
    parser = argparse.ArgumentParser(
        description="Compare the defaults with their PowMul configurations.")
    parser.add_argument("--root", help="experiments directory (default: "
                        "$%s or <repository>/experiments)"
                        % ecj_runner.ENV_ROOT)
    parser.add_argument("--quick", action="store_true",
                        help="read the results of --quick runs")
    parser.add_argument("--output", help="write the Markdown to this file")
    args = parser.parse_args(argv)
    text = report(ecj_runner.resolve_root(args.root), args.quick)
    if args.output:
        Path(args.output).write_text(text, encoding="utf8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
