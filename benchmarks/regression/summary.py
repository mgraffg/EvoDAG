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
"""Turn the results of the regression experiments into ranked tables.

    python benchmarks/regression/summary.py
    python benchmarks/regression/summary.py --quick --output tables.md
    python benchmarks/regression/summary.py --repeats 1

Prints Markdown with four tables: the test RMSE of the EvoDAG configurations;
the test RMSE of the configurations and the scikit-learn regressors together;
the R² of the same systems; and their training seconds per training example.
The score of a system on a dataset is the mean over every (repeat, fold) of
the dataset's OpenML task, and only when every one of them has a result;
otherwise the cell is ``-`` and the dataset is incomplete for that system
(``--repeats N`` expects only the first N repeats of each task). An
EvoDAG unit counts only with the expected number of members (30, or 3 with
``--quick``) and ``"interface": "sklearn"``; a fold with an ``error`` counts
as missing.

The rank of a system on a dataset is in parentheses: 1 plus the number of
systems that are strictly better (lower RMSE and time, higher R²), so a tie
shares the best rank. Each table ends with the average rank over the datasets
where every system of the table has a result, the list of the datasets left
out, and the p-value of the Friedman test (scipy, optional). RMSE is never
averaged across datasets because its scale differs from one to another.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_runner():
    "``run.py`` loaded by path, as the module ``regression_run``"
    name = "regression_run"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE / "run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


runner = _load_runner()
configs = runner.configs

MEASURES = ("rmse", "r2", "seconds")
# the key of each measure in a result
KEYS = {"rmse": "rmse", "r2": "r2", "seconds": "fit_seconds_per_sample"}


# -- reading the results ---------------------------------------------------

def read_manifest(base):
    "Entries of ``data/manifest.json`` by name ({} if there is none)"
    path = Path(base) / "data" / "manifest.json"
    if not path.exists():
        return {}
    with open(path) as fpt:
        return {e["name"]: e for e in json.load(fpt)}


def expected_folds(entry, repeats=None):
    """The ``(repeat, fold)`` pairs of a manifest entry; only those of the
    first ``repeats`` repeats when it is given (a review fix added after the
    campaign of repeat 0, so that it can be summarised)."""
    n_repeats = int(entry["n_repeats"])
    if repeats is not None:
        n_repeats = min(n_repeats, repeats)
    return [(r, f) for r in range(n_repeats)
            for f in range(int(entry["n_folds"]))]


def read_fold(base, dataset, system, repeat, fold, quick=False):
    """The result of a system (a configuration or a regressor) on a fold, or
    ``None`` when it is missing, unfinished (another number of members, not
    ``"interface": "sklearn"``) or an error."""
    if system in configs.CONFIGS:
        path = runner.unit_dir(base, dataset, system, repeat, fold,
                               quick) / "result.json"
        if not runner.result_has_members(path, configs.n_members(quick)):
            return None
    else:
        path = runner.sklearn_result_path(base, dataset, system, repeat,
                                          fold, quick)
    try:
        with open(path) as fpt:
            result = json.load(fpt)
    except (OSError, ValueError):
        return None
    if not isinstance(result, dict) or "error" in result:
        return None
    return result


def mean_or_none(values):
    "The mean of ``values``, or ``None`` if one is ``None`` or there are none"
    if not values or any(v is None for v in values):
        return None
    return float(sum(values)) / len(values)


def collect(base, manifest, datasets, systems, quick=False, repeats=None):
    """``{measure: {dataset: {system: value or None}}}`` for the measures
    ``rmse``, ``r2`` and ``seconds`` (per training example): the mean over
    every fold of the dataset's task, ``None`` when a fold has no usable
    result (or the dataset is not in the manifest)."""
    tables = {m: {} for m in MEASURES}
    for dataset in datasets:
        folds = (expected_folds(manifest[dataset], repeats)
                 if dataset in manifest else [])
        for m in MEASURES:
            tables[m][dataset] = {}
        for system in systems:
            results = [read_fold(base, dataset, system, r, f, quick)
                       for r, f in folds]
            for m in MEASURES:
                tables[m][dataset][system] = mean_or_none(
                    [None if x is None else x.get(KEYS[m]) for x in results])
    return tables


# -- ranks -----------------------------------------------------------------

def rank_row(values, higher_is_better=True):
    """Ranks of one dataset: ``{system: rank}`` for the systems that have a
    number. 1 plus the number of strictly better systems, so a tie shares the
    lowest (best) rank and the next ranks are skipped."""
    numbers = {s: v for s, v in values.items() if v is not None}
    ranks = {}
    for system, value in numbers.items():
        if higher_is_better:
            better = sum(1 for v in numbers.values() if v > value)
        else:
            better = sum(1 for v in numbers.values() if v < value)
        ranks[system] = 1 + better
    return ranks


def complete_datasets(table, systems):
    "Datasets where every system has a number"
    return [d for d, row in table.items()
            if all(row.get(s) is not None for s in systems)]


def average_ranks(table, systems, higher_is_better=True):
    """Average rank of every system over the complete datasets, and those
    datasets."""
    complete = complete_datasets(table, systems)
    if not complete:
        return {s: None for s in systems}, complete
    total = {s: 0.0 for s in systems}
    for dataset in complete:
        for s, r in rank_row({s: table[dataset][s] for s in systems},
                             higher_is_better).items():
            total[s] += r
    return {s: total[s] / len(complete) for s in systems}, complete


def friedman_pvalue(table, systems, datasets):
    "Text with the p-value of the Friedman test over the given datasets"
    try:
        from scipy.stats import friedmanchisquare
    except ImportError:
        return "not computed (scipy is not installed)"
    if len(systems) < 3 or len(datasets) < 2:
        return ("not computed (it needs at least 3 systems and 2 complete "
                "datasets)")
    columns = [[table[d][s] for d in datasets] for s in systems]
    try:
        _, p = friedmanchisquare(*columns)
    except ValueError as error:
        return "not computed (%s)" % error
    return "%.3g" % p


# -- Markdown --------------------------------------------------------------

def cell(value, rank, fmt):
    "A table cell: the number and its rank, or a dash"
    if value is None:
        return "-"
    return "%s (%d)" % (fmt % value, rank)


def markdown_table(header, rows):
    "A Markdown table from a header list and a list of rows"
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def ranked_table(title, table, systems, datasets, fmt, higher_is_better,
                 unit):
    """Markdown of one measure: the text, the table (columns sorted by
    average rank), the datasets left out and the Friedman p-value. Returns
    ``(text, average_ranks)``."""
    averages, complete = average_ranks(table, systems, higher_is_better)
    position = {s: i for i, s in enumerate(systems)}
    ordered = sorted(systems, key=lambda s: (
        averages[s] is None, averages[s] if averages[s] is not None else 0,
        position[s]))
    incomplete = [d for d in datasets if d not in complete]
    lines = ["### %s" % title, "",
             "%s. The rank of the system on the dataset is in parentheses "
             "(1 is best). The average rank uses the %d datasets where "
             "every system has a result%s."
             % (unit, len(complete),
                "; incomplete: " + ", ".join(incomplete)
                if incomplete else ""), ""]
    rows = []
    for dataset in datasets:
        ranks = rank_row(table[dataset], higher_is_better)
        rows.append([dataset] + [cell(table[dataset][s], ranks.get(s), fmt)
                                 for s in ordered])
    rows.append(["**Average rank**"] + [
        "-" if averages[s] is None else "%.2f" % averages[s]
        for s in ordered])
    lines.append(markdown_table(["dataset"] + ordered, rows))
    lines += ["", "Friedman test p-value over the %d complete datasets: %s."
              % (len(complete), friedman_pvalue(table, systems, complete))]
    return "\n".join(lines), averages


def found_datasets(base, quick=False):
    "Datasets that have a directory of results"
    results = runner.results_dir(base, quick)
    if not results.exists():
        return []
    return sorted(p.name for p in results.iterdir() if p.is_dir())


def summarize(base, quick=False, repeats=None):
    """The Markdown of the four tables (on the first ``repeats`` repeats of
    each task when it is given)"""
    manifest = read_manifest(base)
    datasets = list(manifest)
    datasets += [d for d in found_datasets(base, quick) if d not in datasets]
    evodag = list(configs.CONFIGS)
    everything = evodag + list(configs.SKLEARN_NAMES)
    tables = collect(base, manifest, datasets, everything, quick, repeats)
    mean = "the mean over every repeat and fold of the dataset's OpenML task"
    if repeats is not None:
        mean += " (only the first %d repeat%s)" % (repeats,
                                                  "" if repeats == 1 else "s")
    out = ["# Regression experiments on OpenML-CTR23", "",
           "EvoDAG systems are an ensemble of %d `EvoDAGRegressor` (the median "
           "of the members); the scikit-learn regressors have default "
           "parameters after a `StandardScaler`. Each number is %s; a `-` "
           "is a dataset where some fold has no result."
           % (configs.n_members(quick), mean)]
    if quick:
        out += ["", "These are `--quick` results: tiny parameters, not the "
                "results of the experiments."]
    sub = lambda table, systems: {d: {s: table[d][s] for s in systems}
                                  for d in table}
    specs = [
        ("RMSE of the EvoDAG configurations", tables["rmse"], evodag,
         "%.4g", False, "Test RMSE (lower is better)"),
        ("RMSE of EvoDAG and the scikit-learn regressors", tables["rmse"],
         everything, "%.4g", False, "Test RMSE (lower is better)"),
        ("R² of EvoDAG and the scikit-learn regressors", tables["r2"],
         everything, "%.3f", True, "Test R² (higher is better)"),
        ("Training time per training example", tables["seconds"],
         everything, "%.2e", False,
         "Seconds of training per training example (the sum over the "
         "members for EvoDAG); the rank 1 is the fastest"),
    ]
    for title, table, systems, fmt, higher, unit in specs:
        text, _ = ranked_table(title, sub(table, systems), systems, datasets,
                               fmt, higher, unit)
        out += ["", text]
    return "\n".join(out) + "\n"


# -- command line ----------------------------------------------------------

def main(argv=None):
    "Command line; returns the exit status"
    parser = argparse.ArgumentParser(
        description="Tables of the regression experiments.")
    parser.add_argument("--quick", action="store_true",
                        help="read the results of --quick runs")
    parser.add_argument("--repeats", type=int, metavar="N",
                        help="expect only the first N repeats of each task")
    parser.add_argument("--output", help="write the Markdown to this file")
    parser.add_argument("--root", help="experiments directory (default: "
                        "$%s or <repository>/experiments); the files are in "
                        "its regression subdirectory" % runner.ENV_ROOT)
    args = parser.parse_args(argv)
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be at least 1")
    text = summarize(runner.resolve_base(args.root), args.quick,
                     args.repeats)
    if args.output:
        Path(args.output).write_text(text, encoding="utf8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
