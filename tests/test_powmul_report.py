"""Tests of ``benchmarks/powmul/report.py`` on synthetic result files in
``tmp_path``: nothing is fitted."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "powmul" / "report.py"


def load():
    name = "powmul_report"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


report = load()


def write_result(directory, members=30, commit="abc", dirty=False, **values):
    directory.mkdir(parents=True, exist_ok=True)
    result = dict(members=members, interface="sklearn",
                  environment=dict(git_commit=commit, git_dirty=dirty))
    result.update(values)
    (directory / "result.json").write_text(json.dumps(result))


# classification: dataset -> {system: (macro_f1, fit_seconds)}; the manifest
# order is not alphabetical
CLS = {"c": {"rnd-rnd": (0.9, 50.0), "rnd-rnd-pow": (0.88, 50.0)},
       "a": {"rnd-rnd": (0.8, 100.0), "rnd-rnd-pow": (0.85, 200.0)},
       "b": {"rnd-rnd": (0.7, 100.0), "rnd-rnd-pow": (0.7, 150.0)},
       "d": {"rnd-rnd": (0.6, 10.0)}}


def make_classification(root):
    data = root / "data"
    data.mkdir(parents=True)
    names = list(CLS) + ["e"]
    (data / "manifest.json").write_text(json.dumps([{"name": n}
                                                    for n in names]))
    for dataset, systems in CLS.items():
        for system, (f1, seconds) in systems.items():
            write_result(root / "results" / dataset / system,
                         commit="c-pow" if system.endswith("pow") else "c-def",
                         macro_f1=f1, fit_seconds=seconds)
    # an ensemble of another size does not count
    write_result(root / "results" / "e" / "rnd-rnd", macro_f1=0.5,
                 fit_seconds=1.0)
    write_result(root / "results" / "e" / "rnd-rnd-pow", members=3,
                 macro_f1=0.5, fit_seconds=1.0)


# regression: dataset -> {system: (rmse per fold, r2, fit_seconds per fold)}
REG = {"y": {"prs-fit": ([2.0] * 10, 0.5, 30.0),
             "prs-fit-pow": ([2.5] * 10, 0.4, 30.0)},
       "x": {"prs-fit": ([1.0 + 0.1 * k for k in range(10)], 0.8, 10.0),
             "prs-fit-pow": ([0.9 + 0.1 * k for k in range(10)], 0.85, 40.0)},
       "w": {"prs-fit": ([3.0] * 10, 0.1, 5.0),
             "prs-fit-pow": ([2.0] * 10, 0.3, 10.0)},
       "z": {"prs-fit": ([1.0] * 10, 0.9, 1.0),
             "prs-fit-pow": ([1.0] * 9, 0.9, 1.0)}}


def make_regression(root):
    base = root / "regression"
    data = base / "data"
    data.mkdir(parents=True)
    (data / "manifest.json").write_text(json.dumps(
        [{"name": n, "n_repeats": 10, "n_folds": 10} for n in REG]))
    for dataset, systems in REG.items():
        for system, (rmses, r2, seconds) in systems.items():
            for fold, rmse in enumerate(rmses):
                write_result(base / "results" / dataset / system /
                             ("r0-f%d" % fold), rmse=rmse, r2=r2,
                             fit_seconds=seconds,
                             commit="r-pow" if system.endswith("pow")
                             else "r-def", dirty=(dataset == "w" and fold == 3
                                                  and system == "prs-fit"))


@pytest.fixture
def root(tmp_path):
    make_classification(tmp_path)
    make_regression(tmp_path)
    return tmp_path


def section(text, title):
    "The lines of a section (## title) up to the next one"
    lines = text.splitlines()
    start = [i for i, x in enumerate(lines) if x.startswith("## " + title)][0]
    end = [i for i, x in enumerate(lines) if x.startswith("## ")
           and i > start]
    return lines[start:end[0] if end else len(lines)]


def table_rows(lines, header):
    "The rows of the table that follows the subsection ``header``"
    start = [i for i, x in enumerate(lines) if x.startswith("### " + header)][0]
    rows = []
    for line in lines[start + 1:]:
        if line.startswith("###"):
            break
        if line.startswith("| ") and not line.startswith("| dataset"):
            rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows


def sentence(lines, header):
    start = [i for i, x in enumerate(lines) if x.startswith("### " + header)][0]
    return [x for x in lines[start + 1:] if x.startswith("PowMul wins")][0]


def test_classification_numbers(root):
    stats = pytest.importorskip("scipy.stats")
    text = report.report(root, today="2026-01-01")
    lines = section(text, "Classification")
    assert "Datasets used: 3 of 5" in lines[2]
    incomplete = [x for x in lines if x.startswith("Incomplete")][0]
    assert incomplete == ("Incomplete datasets (left out): d (missing "
                          "`rnd-rnd-pow`), e (missing `rnd-rnd-pow`).")
    rows = table_rows(lines, "Macro-F1")
    # the order of the manifest
    assert rows == [["c", "0.9000", "0.8800", "-0.0200"],
                    ["a", "0.8000", "0.8500", "+0.0500"],
                    ["b", "0.7000", "0.7000", "+0.0000"]]
    p = stats.wilcoxon([0.88, 0.85, 0.7], [0.9, 0.8, 0.7],
                       zero_method="wilcox", alternative="two-sided").pvalue
    assert sentence(lines, "Macro-F1") == (
        "PowMul wins 1, ties 1 and loses 1 of 3 datasets; the difference "
        "(PowMul minus default) has mean +0.0100 and median +0.0000; "
        "Wilcoxon signed-rank test (two-sided): p = %.3g." % p)
    time = [x for x in lines if x.startswith("Median over the datasets")][0]
    assert ": 1.500." in time
    assert ("Total CPU hours: `rnd-rnd` %.2f, `rnd-rnd-pow` %.2f."
            % (250 / 3600, 400 / 3600)) in time


def test_regression_numbers(root):
    stats = pytest.importorskip("scipy.stats")
    text = report.report(root, today="2026-01-01")
    lines = section(text, "Regression")
    assert "Datasets used: 3 of 4" in lines[2]
    assert [x for x in lines if x.startswith("Incomplete")] == [
        "Incomplete datasets (left out): z (missing `prs-fit-pow`)."]
    rows = table_rows(lines, "RMSE")
    # the mean over the ten folds
    assert rows == [["y", "2", "2.5", "+0.5"],
                    ["x", "1.45", "1.35", "-0.1"],
                    ["w", "3", "2", "-1"]]
    default = [2.0, 1.45, 3.0]
    powmul = [2.5, 1.35, 2.0]
    p = stats.wilcoxon(powmul, default, zero_method="wilcox",
                       alternative="two-sided").pvalue
    assert sentence(lines, "RMSE") == (
        "PowMul wins 2, ties 0 and loses 1 of 3 datasets; the difference "
        "(PowMul minus default) has mean %+.4g and median -0.1; Wilcoxon "
        "signed-rank test (two-sided): p = %.3g." % (np.mean(
            np.subtract(powmul, default)), p))
    rows = table_rows(lines, "R²")
    assert [r[0] for r in rows] == ["y", "x", "w"]
    assert sentence(lines, "R²").startswith(
        "PowMul wins 2, ties 0 and loses 1 of 3 datasets")
    time = [x for x in lines if x.startswith("Median over the datasets")][0]
    # ratios 1, 4 and 2 of the seconds summed over the folds
    assert ": 2.000." in time
    assert ("Total CPU hours: `prs-fit` %.2f, `prs-fit-pow` %.2f."
            % (450 / 3600, 800 / 3600)) in time


def test_header_and_commits(root):
    pytest.importorskip("scipy.stats")
    text = report.report(root, today="2026-01-01")
    assert text.startswith("# PowMul against the defaults\n\nDate: 2026-01-01.")
    assert "Datasets used: 3 in classification and 3 in regression." in text
    assert "- `rnd-rnd`: `c-def`" in text
    assert "- `rnd-rnd-pow`: `c-pow`" in text
    assert "- `prs-fit`: `r-def`, `r-def (dirty)`" in text
    assert "- `prs-fit-pow`: `r-pow`" in text
    # deterministic apart from the date
    again = report.report(root, today="2027-02-02")
    assert again.replace("2027-02-02", "2026-01-01") == text


def test_without_scipy(root, monkeypatch):
    monkeypatch.setattr(report, "load_wilcoxon", lambda: None)
    text = report.report(root, today="2026-01-01")
    assert text.count("p = not computed (scipy is not installed).") == 3
    assert "PowMul wins 1, ties 1 and loses 1 of 3 datasets" in text


def test_compare_values_edge_cases():
    out = report.compare_values([], [], True, None)
    assert out["n"] == 0 and out["mean"] is None
    assert report.fmt_p(out) == "not computed (scipy is not installed)"

    def never(*args, **kwargs):
        raise AssertionError("not called when every difference is zero")
    out = report.compare_values([1.0, 2.0], [1.0, 2.0], False, never)
    assert out["ties"] == 2 and out["p"] == 1.0 and not out["tested"]
    assert report.fmt_p(out) == "1 (every difference is zero)"
    assert report.fmt_p(report.compare_values([], [], True, never)) == "-"


def test_command_line(root, tmp_path, capsys):
    pytest.importorskip("scipy.stats")
    output = tmp_path / "report.md"
    assert report.main(["--root", str(root), "--output", str(output)]) == 0
    text = output.read_text(encoding="utf8")
    assert "## Classification: `rnd-rnd-pow` against `rnd-rnd`" in text
    assert "## Regression: `prs-fit-pow` against `prs-fit`" in text
    assert report.main(["--root", str(root)]) == 0
    assert capsys.readouterr().out == text
    # an empty directory: every dataset is missing, nothing fails
    empty = tmp_path / "empty"
    empty.mkdir()
    assert report.main(["--root", str(empty)]) == 0
    assert "Datasets used: 0 in classification and 0 in regression." in (
        capsys.readouterr().out)
