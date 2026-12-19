"""Tests of ``benchmarks/regression/compare.py`` on synthetic tables and on
small synthetic results trees of both tasks, written in ``tmp_path``."""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "benchmarks" / "regression"


def load(name, filename):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


compare = load("regression_compare", "compare.py")

# every configuration but default (review fix-1 added the agreement and -all
# configurations to regression)
SHARED = ["fit-fit", "rnd-rnd", "sim-rnd", "sim-fit", "prs-rnd", "prs-fit",
          "ads-rnd", "ads-fit--fit",
          "agr-rnd", "agr-fit", "agr-rnd-all", "agr-fit-all", "sim-rnd-all",
          "sim-fit-all", "prs-rnd-all", "prs-fit-all", "agr-fit--fit",
          "agr-rnd--fit", "ads-rnd-all", "ads-fit--fit-all"]


def test_shared_configurations_and_common_pairs():
    assert compare.shared_configs() == SHARED
    assert compare.shared_configs(["default", "b", "a"], ["a", "b", "c"]) == [
        "b", "a"]
    pairs = compare.common_pairs()
    assert len(pairs) == 12
    labels = [label for label, _, _ in pairs]
    assert "LinearRegression / LogisticRegression" in labels
    assert "SVR / SVC" in labels and "LinearSVR / LinearSVC" in labels
    assert "SGD" in labels and "MLP" in labels
    assert not {"Perceptron", "NearestCentroid", "GaussianNB",
                "BernoulliNB"} & {c for _, c, _ in pairs}
    # every name exists in its task
    assert {c for _, c, _ in pairs} <= set(compare.ecj_configs.SKLEARN_NAMES)
    assert {r for _, _, r in pairs} <= set(compare.configs.SKLEARN_NAMES)


def test_reranking_in_both_directions_with_a_tie():
    table = {"d1": {"a": 3.0, "b": 3.0, "c": 1.0, "x": 9.0},
             "d2": {"a": 2.0, "b": 1.0, "c": 3.0, "x": 9.0},
             "d3": {"a": 1.0, "b": None, "c": 2.0, "x": 9.0}}
    # higher is better: d1 a 1, b 1, c 3; d2 a 2, b 3, c 1; x is not ranked
    averages, complete = compare.average_ranks(table, ["a", "b", "c"], True)
    assert complete == ["d1", "d2"]  # d3 misses b
    assert averages == {"a": 1.5, "b": 2.0, "c": 2.0}
    averages, _ = compare.average_ranks(table, ["a", "b", "c"], False)
    assert averages == {"a": 2.0, "b": 1.5, "c": 2.0}


def test_correlations():
    assert compare.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1)
    assert compare.kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(
        -1)
    assert compare.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)
    # a tie in y: pairs (+1, +1, 0) over sqrt(3 * 2)
    assert compare.kendall_tau_b([1, 2, 3], [1, 1, 2]) == pytest.approx(
        2 / np.sqrt(6))
    # mid-ranks 1.5, 1.5, 3 against 1, 2, 3
    assert compare.spearman([1, 2, 3], [1, 1, 2]) == pytest.approx(
        1.5 / np.sqrt(3))
    assert compare.midranks([3, 1, 3, 2]).tolist() == [3.5, 1, 3.5, 2]
    assert compare.kendall_tau_b([1, 1], [1, 2]) is None
    stats = pytest.importorskip("scipy.stats")
    x, y = [1, 2, 3, 4, 5], [2, 1, 4, 3, 5]
    assert compare.spearman(x, y) == pytest.approx(stats.spearmanr(x, y)[0])
    assert compare.kendall_tau_b(x, y) == pytest.approx(
        stats.kendalltau(x, y)[0])
    assert compare.kendall_tau_b([1, 2, 3], [1, 1, 2]) == pytest.approx(
        stats.kendalltau([1, 2, 3], [1, 1, 2])[0])
    assert compare.correlation_pvalues(x, y).startswith("p-values: Spearman")


def write_trees(root, missing_regression=None):
    """Classification (2 datasets) and regression (3 datasets, 1 repeat of
    2 folds) results for every system of both tasks; a system's score grows
    with its position, so the orders are known"""
    root = Path(root)
    ecj_configs, configs = compare.ecj_configs, compare.configs
    (root / "data").mkdir(parents=True)
    (root / "data" / "manifest.json").write_text(json.dumps(
        [{"name": d} for d in ("c1", "c2")]))
    # the shared configurations in the regression order (since review fix-1
    # the two tasks list them in different orders), so that their orders in
    # the two tasks are exactly opposite
    shared = [s for s in configs.CONFIGS if s in ecj_configs.CONFIGS]
    cls_systems = (shared + [s for s in ecj_configs.CONFIGS
                             if s not in shared]
                   + ecj_configs.SKLEARN_NAMES)
    for d in ("c1", "c2"):
        for k, s in enumerate(cls_systems):
            if s in ecj_configs.CONFIGS:
                path = root / "results" / d / s / "result.json"
                record = {"members": 30, "interface": "sklearn"}
            else:
                path = root / "results" / d / "sklearn" / (s + ".json")
                record = {}
            path.parent.mkdir(parents=True, exist_ok=True)
            record.update(macro_f1=0.5 + 0.01 * k,
                          fit_seconds_per_sample=0.1)
            path.write_text(json.dumps(record))
    base = root / "regression"
    (base / "data").mkdir(parents=True)
    (base / "data" / "manifest.json").write_text(json.dumps(
        [{"name": d, "n_repeats": 1, "n_folds": 2}
         for d in ("r1", "r2", "r3")]))
    reg_systems = list(configs.CONFIGS) + configs.SKLEARN_NAMES
    for d in ("r1", "r2", "r3"):
        for k, s in enumerate(reg_systems):
            if (d, s) == missing_regression:
                continue
            for fold in (0, 1):
                if s in configs.CONFIGS:
                    path = compare.runner.unit_dir(base, d, s, 0, fold) \
                        / "result.json"
                    record = {"members": 30, "interface": "sklearn"}
                else:
                    path = compare.runner.sklearn_result_path(base, d, s, 0,
                                                              fold)
                    record = {}
                path.parent.mkdir(parents=True, exist_ok=True)
                record.update(rmse=1.0 + k, r2=0.5,
                              fit_seconds_per_sample=0.1)
                path.write_text(json.dumps(record))
    return root


def test_compare_on_synthetic_trees(tmp_path):
    root = write_trees(tmp_path, missing_regression=("r3", "SVR"))
    text = compare.compare(str(root))
    assert "the 2 classification datasets and the 2 regression datasets" \
        in text  # r3 lacks SVR, a common algorithm
    assert "the 2 classification datasets and the 3 regression datasets" \
        in text  # the shared configurations are complete on r3
    assert "`default`" in text
    first = text[:text.index("The best EvoDAG configuration")]
    rows = {line.split("|")[1].strip(): [c.strip() for c in
                                         line.split("|")[2:-1]]
            for line in first.splitlines() if line.startswith("| ")}
    # classification: a higher macro-F1 for later systems, so the last of
    # the classifiers (MLP) is first; regression: a lower RMSE for earlier
    # systems, so fit-fit is first
    assert rows["MLP"][1] == "1.00" and rows["fit-fit"][2] == "1.00"
    assert rows["SVR / SVC"][0] == "scikit-learn"
    assert rows["fit-fit"][0] == "EvoDAG"
    # the shared configurations keep opposite orders: rho -1
    assert "Spearman's rho -1.000, Kendall's tau-b -1.000" in text
    assert text.count("Friedman test p-value:") == 2  # the two analyses of fix-3


def test_no_results(tmp_path, capsys):
    text = compare.compare(str(tmp_path))
    assert "over the 0 classification datasets and the 0 regression" in text
    assert "are not computed: a task has no complete dataset" in text
    assert compare.main(["--root", str(tmp_path)]) == 0
    assert "## The shared configurations" in capsys.readouterr().out
    out = tmp_path / "c.md"
    assert compare.main(["--root", str(tmp_path), "--repeats", "2",
                         "--output", str(out)]) == 0
    assert "the first 2 repeats" in out.read_text(encoding="utf8")
    with pytest.raises(SystemExit):
        compare.main(["--root", str(tmp_path), "--repeats", "0"])


def test_the_readme_names_the_script_and_its_options():
    readme = (SCRIPTS / "README.md").read_text()
    assert "`compare.py`" in readme
    assert "## Classification and regression" in readme
    out = subprocess.run([sys.executable, str(SCRIPTS / "compare.py"),
                          "--help"], stdout=subprocess.PIPE,
                         check=True).stdout.decode()
    for option in set(re.findall(r"--[a-z][a-z-]*", out)):
        if option != "--help":
            assert option in readme, option


# -- the rank analysis of review fix-4 -------------------------------------

def three_tables():
    """2 classification and 3 regression datasets over the systems a, b, c
    (c1 and r3 have a tie; r4 misses b)"""
    cls = {"c1": {"a": 0.9, "b": 0.9, "c": 0.1},   # ranks 1, 1, 3
           "c2": {"a": 0.1, "b": 0.5, "c": 0.9}}   # ranks 3, 2, 1
    reg = {"r1": {"a": 1.0, "b": 2.0, "c": 3.0},   # ranks 1, 2, 3
           "r2": {"a": 1.0, "b": 2.0, "c": 3.0},   # ranks 1, 2, 3
           "r3": {"a": 5.0, "b": 1.0, "c": 1.0},   # ranks 3, 1, 1
           "r4": {"a": 1.0, "b": None, "c": 2.0}}
    return cls, reg


def test_the_combined_rank_pools_the_datasets():
    cls, reg = three_tables()
    systems = ["a", "b", "c"]
    cls_ranks = compare.dataset_ranks(cls, systems, True)
    reg_ranks = compare.dataset_ranks(reg, systems, False)
    assert list(reg_ranks) == ["r1", "r2", "r3"]  # r4 misses b
    pooled = {**{("c", d): r for d, r in cls_ranks.items()},
              **{("r", d): r for d, r in reg_ranks.items()}}
    combined = compare.mean_ranks(pooled, systems)
    # the mean of the 5 per-dataset ranks ...
    assert combined["a"] == pytest.approx((1 + 3 + 1 + 1 + 3) / 5)
    assert combined["b"] == pytest.approx((1 + 2 + 2 + 2 + 1) / 5)
    # ... not the mean of the two task averages
    cls_avg = compare.mean_ranks(cls_ranks, systems)
    reg_avg = compare.mean_ranks(reg_ranks, systems)
    assert combined["a"] != pytest.approx((cls_avg["a"] + reg_avg["a"]) / 2)
    assert compare.mean_ranks({}, systems) == {s: None for s in systems}


def test_places_follow_the_averages_and_ties_share():
    assert compare.places({"a": 2.0, "b": 1.0, "c": 2.0, "d": 3.5,
                           "e": None}) == {"a": 2, "b": 1, "c": 2, "d": 4,
                                           "e": None}


def test_the_analysis_table(monkeypatch):
    cls, reg = three_tables()
    text = compare.analysis_three_rankings(cls, reg, ["a"],
                                           [("b", "b", "b"), ("c", "c", "c")])
    rows = {line.split("|")[1].strip(): [x.strip() for x in
                                         line.split("|")[2:-1]]
            for line in text.splitlines() if line.startswith("| ")
            and not line.startswith("| system")}
    # a: classification 2.00 (2), regression 1.67 (1), both 1.80
    assert rows["a"] == ["EvoDAG", "2.00", "2", "1.67", "1", "1.80", "2"]
    assert rows["b"][5:] == ["1.60", "1"]
    assert "- Classification: 2 datasets" in text
    assert "- Regression: 3 datasets" in text
    assert "- Both tasks: 5 datasets" in text
    assert ("Best EvoDAG configuration: classification `a` (place 2); "
            "regression `a` (place 1); both tasks `a` (place 2).") in text
    # the combined order sorts the rows
    order = [line.split("|")[1].strip() for line in text.splitlines()
             if line.startswith("| ") and not line.startswith("| system")]
    assert order == ["b", "a", "c"]


def test_the_combined_friedman_uses_every_pooled_dataset(monkeypatch):
    stats = pytest.importorskip("scipy.stats")
    cls, reg = three_tables()
    systems = ["a", "b", "c"]
    pooled = {**{("c", d): r for d, r in
                 compare.dataset_ranks(cls, systems, True).items()},
              **{("r", d): r for d, r in
                 compare.dataset_ranks(reg, systems, False).items()}}
    _, p = stats.friedmanchisquare(*[[pooled[d][s] for d in pooled]
                                     for s in systems])
    assert compare.friedman_ranks(pooled, systems) == "%.3g" % p
    seen = []
    original = compare.summary.friedman_pvalue
    monkeypatch.setattr(compare.summary, "friedman_pvalue",
                        lambda t, s, d: seen.append(len(d)) or original(
                            t, s, d))
    compare.analysis_three_rankings(cls, reg, ["a"],
                                    [("b", "b", "b"), ("c", "c", "c")])
    assert seen == [2, 3, 5]


def test_the_rank_analysis_comes_first_and_handles_no_results(tmp_path):
    text = compare.compare(str(tmp_path))
    assert text.index("## Rank analysis") < text.index(
        "## EvoDAG against the same competitors")
    assert "- Both tasks: 0 datasets, Friedman test p-value not computed" \
        in text
    assert "Best EvoDAG configuration: classification -; regression -; " \
           "both tasks -." in text
