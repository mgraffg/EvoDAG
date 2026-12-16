"""Tests of ``benchmarks/regression/summary.py`` on a synthetic tree of
results in the layout of ``run.py``, written in ``tmp_path``."""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "benchmarks" / "regression"


def load(name, filename):
    "A script of benchmarks/regression loaded by path under a unique name"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


summary = load("regression_summary", "summary.py")
runner = summary.runner
configs = summary.configs

EVODAG = ["default", "rnd-rnd", "sim-fit"]
SKLEARN = ["Ridge", "SVR"]
SYSTEMS = EVODAG + SKLEARN
DATASETS = ["d1", "d2", "d3"]

# (rmse of fold 0, rmse of fold 1, r2, seconds per example) per dataset
VALUES = {
    "d1": {"default": (1, 3, .5, .3), "rnd-rnd": (2, 2, .5, .2),
           "sim-fit": (4, 4, .2, .1), "Ridge": (1, 1, .9, .01),
           "SVR": (5, 5, .1, .02)},
    "d2": {"default": (3, 3, .3, .3), "rnd-rnd": (1, 1, .9, .2),
           "sim-fit": (2, 2, .6, .1), "Ridge": (4, 4, .2, .01),
           "SVR": (5, 5, .1, .02)},
    "d3": {"default": (1, 1, .5, .3), "rnd-rnd": (2, 2, .5, .2),
           "sim-fit": (3, 3, .5, .1), "Ridge": (4, 4, .5, .01),
           "SVR": (5, 5, .5, .02)},
}


@pytest.fixture(autouse=True)
def few_systems(monkeypatch):
    "Three configurations and two regressors instead of all of them"
    monkeypatch.setattr(configs, "CONFIGS",
                        {n: configs.CONFIGS[n] for n in EVODAG})
    monkeypatch.setattr(configs, "SKLEARN_NAMES", list(SKLEARN))


def write_manifest(base, datasets=DATASETS):
    data = Path(base) / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "manifest.json").write_text(json.dumps(
        [{"name": d, "n_examples": 100, "n_repeats": 1, "n_folds": 2}
         for d in datasets]))


def write_fold(base, dataset, system, fold, rmse, r2, seconds, quick=False,
               members=None, error=None, interface="sklearn"):
    if system in EVODAG:
        directory = runner.unit_dir(base, dataset, system, 0, fold, quick)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "result.json"
        record = {"members": (configs.n_members(quick) if members is None
                              else members), "interface": interface}
    else:
        path = runner.sklearn_result_path(base, dataset, system, 0, fold,
                                          quick)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {}
    if error is not None:
        record["error"] = error
    else:
        record.update(rmse=rmse, mae=rmse / 2, r2=r2,
                      fit_seconds_per_sample=seconds)
    path.write_text(json.dumps(record))


@pytest.fixture
def base(tmp_path):
    """The synthetic results: d3 is incomplete for sim-fit (a missing fold),
    rnd-rnd (a wrong number of members) and SVR (an error)."""
    base = runner.resolve_base(str(tmp_path))
    write_manifest(base)
    for dataset, rows in VALUES.items():
        for system, (f0, f1, r2, seconds) in rows.items():
            for fold, rmse in ((0, f0), (1, f1)):
                kwargs = {}
                if dataset == "d3" and system == "sim-fit" and fold == 1:
                    continue
                if dataset == "d3" and system == "rnd-rnd" and fold == 0:
                    kwargs["members"] = 29
                if dataset == "d3" and system == "SVR" and fold == 1:
                    kwargs["error"] = "timeout"
                write_fold(base, dataset, system, fold, rmse, r2, seconds,
                           **kwargs)
    return base


def section(text, title):
    "The text of one table, from its title to the next one"
    start = text.index("### " + title)
    end = text.find("\n### ", start + 1)
    return text[start:] if end < 0 else text[start:end]


def row(text, name):
    "The cells of the row of ``name`` in a table, by column name"
    lines = text.splitlines()
    header = [c.strip() for c in
              [x for x in lines if x.startswith("| dataset")][0].split("|")]
    cells = [c.strip() for c in
             [x for x in lines if x.startswith("| %s " % name)][0].split("|")]
    return dict(zip(header[2:-1], cells[2:-1]))


def test_per_dataset_means_and_missing_folds(base):
    manifest = summary.read_manifest(base)
    tables = summary.collect(base, manifest, DATASETS, SYSTEMS)
    assert tables["rmse"]["d1"] == {"default": 2.0, "rnd-rnd": 2.0,
                                    "sim-fit": 4.0, "Ridge": 1.0, "SVR": 5.0}
    assert tables["r2"]["d2"]["rnd-rnd"] == pytest.approx(0.9)
    assert tables["seconds"]["d1"]["Ridge"] == pytest.approx(0.01)
    # a missing fold, a wrong number of members and an error are missing
    assert tables["rmse"]["d3"] == {"default": 1.0, "rnd-rnd": None,
                                    "sim-fit": None, "Ridge": 4.0,
                                    "SVR": None}
    assert tables["r2"]["d3"]["SVR"] is None
    assert tables["seconds"]["d3"]["sim-fit"] is None


def test_a_result_of_another_interface_does_not_count(base):
    write_fold(base, "d1", "default", 0, 1, .5, .3, interface="native")
    tables = summary.collect(base, summary.read_manifest(base), ["d1"],
                             ["default"])
    assert tables["rmse"]["d1"]["default"] is None


def test_rank_rule_and_directions():
    values = {"a": 2.0, "b": 2.0, "c": 1.0, "d": 3.0, "e": None}
    assert summary.rank_row(values, higher_is_better=False) == {
        "c": 1, "a": 2, "b": 2, "d": 4}
    assert summary.rank_row(values) == {"d": 1, "a": 2, "b": 2, "c": 4}
    table = {"x": {"a": 1.0, "b": 2.0}, "y": {"a": 3.0, "b": None}}
    averages, complete = summary.average_ranks(table, ["a", "b"], False)
    assert complete == ["x"] and averages == {"a": 1.0, "b": 2.0}


def test_the_four_tables(base):
    text = summary.summarize(base)
    evodag = section(text, "RMSE of the EvoDAG configurations")
    # a tie shares the best rank, lower RMSE is better
    assert row(evodag, "d1") == {"default": "2 (1)", "rnd-rnd": "2 (1)",
                                 "sim-fit": "4 (3)"}
    # average ranks over d1 and d2 only: rnd-rnd 1, default 2, sim-fit 2.5
    averages = row(evodag, "**Average rank**")
    assert averages == {"rnd-rnd": "1.00", "default": "2.00",
                        "sim-fit": "2.50"}
    assert ("uses the 2 datasets where every system has a result; "
            "incomplete: d3.") in evodag
    assert row(evodag, "d3") == {"default": "1 (1)", "rnd-rnd": "-",
                                 "sim-fit": "-"}
    every = section(text, "RMSE of EvoDAG and the scikit-learn regressors")
    assert row(every, "**Average rank**") == {
        "rnd-rnd": "1.50", "default": "2.50", "Ridge": "2.50",
        "sim-fit": "3.00", "SVR": "5.00"}
    assert row(every, "d1")["Ridge"] == "1 (1)"
    # higher R² is better
    r2 = section(text, "R² of EvoDAG and the scikit-learn regressors")
    assert row(r2, "d1") == {"Ridge": "0.900 (1)", "default": "0.500 (2)",
                             "rnd-rnd": "0.500 (2)", "sim-fit": "0.200 (4)",
                             "SVR": "0.100 (5)"}
    assert "incomplete: d3." in r2
    # the fastest has rank 1
    timing = section(text, "Training time per training example")
    assert row(timing, "**Average rank**") == {
        "Ridge": "1.00", "SVR": "2.00", "sim-fit": "3.00", "rnd-rnd": "4.00",
        "default": "5.00"}
    assert row(timing, "d2")["Ridge"] == "1.00e-02 (1)"
    # no mean of RMSE across datasets
    assert "Mean" not in text and "mean RMSE" not in text
    assert text.count("Friedman test p-value over the 2 complete "
                      "datasets:") == 4


def test_friedman_pvalue(base):
    pytest.importorskip("scipy")
    text = summary.summarize(base)
    values = re.findall(r"Friedman test p-value over the 2 complete "
                        r"datasets: ([0-9.e-]+)\.", text)
    assert len(values) == 4
    assert all(0 <= float(v) <= 1 for v in values)
    table = {"x": {"a": 1, "b": 2}, "y": {"a": 1, "b": 2}}
    assert summary.friedman_pvalue(table, ["a", "b"], ["x", "y"]).startswith(
        "not computed")


def test_quick_reads_the_quick_results(base):
    assert "These are `--quick` results" not in summary.summarize(base)
    # 30 members in the quick directory is not a quick unit
    write_fold(base, "d1", "default", 0, 7, .5, .3, quick=True, members=30)
    write_fold(base, "d1", "default", 1, 9, .5, .3, quick=True)
    write_fold(base, "d1", "rnd-rnd", 0, 1, .5, .3, quick=True)
    write_fold(base, "d1", "rnd-rnd", 1, 1, .5, .3, quick=True)
    text = summary.summarize(base, quick=True)
    assert "These are `--quick` results" in text
    evodag = section(text, "RMSE of the EvoDAG configurations")
    assert row(evodag, "d1") == {"rnd-rnd": "1 (1)", "default": "-",
                                 "sim-fit": "-"}
    assert "incomplete: d1, d2, d3." in evodag


def test_no_results(tmp_path, capsys):
    base = runner.resolve_base(str(tmp_path))
    # nothing at all: empty tables, no crash
    text = summary.summarize(base)
    assert text.count("### ") == 4
    write_manifest(base)
    text = summary.summarize(base)
    for title in ("RMSE of the EvoDAG configurations",
                  "RMSE of EvoDAG and the scikit-learn regressors",
                  "R² of EvoDAG and the scikit-learn regressors",
                  "Training time per training example"):
        part = section(text, title)
        assert ("uses the 0 datasets where every system has a result; "
                "incomplete: d1, d2, d3.") in part
        assert "Friedman test p-value over the 0 complete datasets: not " \
               "computed" in part
        assert set(row(part, "d2").values()) == {"-"}
    assert summary.main(["--root", str(tmp_path)]) == 0
    assert "### Training time" in capsys.readouterr().out


def test_output_option(base, tmp_path):
    out = tmp_path / "tables.md"
    assert summary.main(["--root", str(base.parent), "--output",
                         str(out)]) == 0
    assert out.read_text(encoding="utf8") == summary.summarize(base)


def test_the_readme_names_every_option():
    readme = (SCRIPTS / "README.md").read_text()
    assert "`summary.py`" in readme
    out = subprocess.run([sys.executable, str(SCRIPTS / "summary.py"),
                          "--help"], stdout=subprocess.PIPE,
                         check=True).stdout.decode()
    for option in set(re.findall(r"--[a-z][a-z-]*", out)):
        if option != "--help":
            assert option in readme, option


def test_repeats_limits_the_expected_folds(tmp_path):
    # review fix: the campaign ran repeat 0 only of the 10 x 10-CV tasks
    base = runner.resolve_base(str(tmp_path))
    data = Path(base) / "data"
    data.mkdir(parents=True)
    (data / "manifest.json").write_text(json.dumps(
        [{"name": "d1", "n_examples": 100, "n_repeats": 3, "n_folds": 2}]))
    for fold, rmse in ((0, 1.0), (1, 3.0)):
        for system in SYSTEMS:
            write_fold(base, "d1", system, fold, rmse, .5, .1)
    manifest = summary.read_manifest(base)
    assert summary.expected_folds(manifest["d1"], 1) == [(0, 0), (0, 1)]
    assert len(summary.expected_folds(manifest["d1"])) == 6
    assert len(summary.expected_folds(manifest["d1"], 5)) == 6
    assert summary.collect(base, manifest, ["d1"], ["Ridge"])["rmse"] == {
        "d1": {"Ridge": None}}
    assert summary.collect(base, manifest, ["d1"], ["Ridge"],
                           repeats=1)["rmse"] == {"d1": {"Ridge": 2.0}}
    text = summary.summarize(base, repeats=1)
    assert "(only the first 1 repeat)" in text
    assert "uses the 1 datasets where every system has a result." in text
    out = tmp_path / "t.md"
    assert summary.main(["--root", str(tmp_path), "--repeats", "1",
                         "--output", str(out)]) == 0
    assert out.read_text(encoding="utf8") == text
    with pytest.raises(SystemExit):
        summary.main(["--root", str(tmp_path), "--repeats", "0"])
