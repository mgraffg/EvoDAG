"""Tests of ``benchmarks/regression/pairwise.py`` (the pairwise tests that
choose the regression default, a review of issues #107 and #108) on a
synthetic tree of results in the layout of ``run.py``, written in
``tmp_path``."""
import importlib.util
import json
import math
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


pairwise = load("regression_pairwise", "pairwise.py")
runner = pairwise.runner
configs = pairwise.configs

EVODAG = ["default", "rnd-rnd", "sim-fit"]
DATASETS = ["d%d" % i for i in range(10)]


@pytest.fixture(autouse=True)
def few_configs(monkeypatch):
    "Three configurations instead of all of them"
    monkeypatch.setattr(configs, "CONFIGS",
                        {n: configs.CONFIGS[n] for n in EVODAG})


def write_unit(base, dataset, config, rmse):
    directory = runner.unit_dir(base, dataset, config, 0, 0, False)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "result.json").write_text(json.dumps({
        "members": configs.n_members(False), "interface": "sklearn",
        "rmse": rmse, "mae": rmse, "r2": 0.5,
        "fit_seconds_per_sample": 0.1}))


@pytest.fixture
def base(tmp_path):
    """Ten datasets of one fold: ``sim-fit`` has the lowest RMSE on every
    one, ``default`` and ``rnd-rnd`` the same RMSE; an eleventh dataset
    misses ``rnd-rnd`` and is left out."""
    base = runner.resolve_base(str(tmp_path))
    data = Path(base) / "data"
    data.mkdir(parents=True)
    (data / "manifest.json").write_text(json.dumps(
        [{"name": d, "n_examples": 100, "n_repeats": 3, "n_folds": 1}
         for d in DATASETS + ["d10"]]))
    for i, dataset in enumerate(DATASETS):
        write_unit(base, dataset, "sim-fit", 1.0 + i)
        write_unit(base, dataset, "default", 2.0 + 2 * i)
        write_unit(base, dataset, "rnd-rnd", 2.0 + 2 * i)
    write_unit(base, "d10", "sim-fit", 1.0)
    write_unit(base, "d10", "default", 1.0)
    return base


def test_holm_by_hand():
    # sorted 0.005, 0.01, 0.03, 0.04 times 4, 3, 2, 1 = 0.02, 0.03, 0.06,
    # 0.04; the running maximum makes the last 0.06
    assert pairwise.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx(
        [0.03, 0.06, 0.06, 0.02])
    # 0.3 * 3 = 0.9, 0.4 * 2 = 0.8 -> 0.9, 0.9 * 1 = 0.9
    assert pairwise.holm([0.4, 0.9, 0.3]) == pytest.approx([0.9, 0.9, 0.9])
    # capped at 1
    assert list(pairwise.holm([0.6, 0.7])) == [1.0, 1.0]
    assert list(pairwise.holm([0.02])) == [0.02]
    assert pairwise.holm([]).size == 0


def test_nemenyi_cd():
    # Demšar 2006, Table 5: q = 3.102 for k = 9
    assert pairwise.NEMENYI_Q05[9] == 3.102
    assert pairwise.nemenyi_cd(9, 35) == pytest.approx(
        3.102 * math.sqrt(90 / 210.0))
    assert pairwise.nemenyi_cd(9, 35) == pytest.approx(2.0307, abs=1e-4)
    assert pairwise.nemenyi_cd(4, 10) == pytest.approx(
        2.569 * math.sqrt(20 / 60.0))
    assert pairwise.nemenyi_cd(11, 35) is None
    assert pairwise.nemenyi_cd(9, 0) is None


def test_the_pairs_on_a_synthetic_tree(base):
    pytest.importorskip("scipy")
    manifest = pairwise.summary.read_manifest(base)
    table = pairwise.summary.collect(base, manifest, DATASETS + ["d10"],
                                     EVODAG, repeats=1)["rmse"]
    results = pairwise.pairwise(table, ["sim-fit", "default", "rnd-rnd"],
                                DATASETS, pairwise.load_wilcoxon())
    assert len(results) == 3
    better = results[("sim-fit", "default")]
    # lower on all ten datasets: the exact two-sided p is 2 / 2**10, and Holm
    # multiplies the two smallest by 3 (then the running maximum)
    assert better["wins"] == 10 and better["losses"] == 0
    assert better["ratio"] == pytest.approx(0.5)
    assert better["p"] == pytest.approx(2 / 1024.0)
    assert better["holm"] == pytest.approx(3 * 2 / 1024.0)
    assert better["significant"] and better["tested"]
    # identical RMSEs: no test, p = 1
    same = results[("default", "rnd-rnd")]
    assert same == dict(ratio=1.0, wins=0, losses=0, p=1.0, tested=False,
                        holm=1.0, significant=False)
    # the reverse lookup swaps wins and losses and inverts the ratio
    back = pairwise.lookup(results, "default", "sim-fit")
    assert back["wins"] == 0 and back["losses"] == 10
    assert back["ratio"] == pytest.approx(2.0)
    assert pairwise.better(results, "sim-fit", "rnd-rnd")
    assert not pairwise.better(results, "rnd-rnd", "sim-fit")


def test_the_markdown(base):
    pytest.importorskip("scipy")
    text = pairwise.analyse(base)
    assert "on the 10 datasets where every configuration has a result; " \
           "incomplete: d10." in text
    assert "3 pairs over 10 datasets (2 tested;" in text
    assert "| sim-fit vs default | 0.5000 | 10 | 0 | 0.001953 | 0.005859 " \
           "| yes |" in text
    assert "| default vs rnd-rnd | 1.0000 | 0 | 0 | 1 (no test) | 1 | no |" \
           in text
    # ranks: sim-fit 1, the two others share rank 2; CD for k = 3, N = 10
    assert "| sim-fit | 1.00 | 0.00 | yes |" in text
    assert "CD = %.2f" % (2.343 * math.sqrt(12 / 60.0)) in text
    assert "## `default` and the best three configurations" in text
    assert "Is the best configuration, `sim-fit`, significantly better " \
           "than `default` (Holm p < 0.05 and median ratio < 1)? yes" in text
    assert "`sim-fit` against `default`: significantly better" in text
    assert "`sim-fit` against `rnd-rnd`: significantly better" in text
    assert "Configurations significantly better than `default`: " \
           "`sim-fit`." in text
    assert "Configurations significantly worse than `default`: none." in text


def test_without_scipy(base, monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy.stats", None)
    assert pairwise.load_wilcoxon() is None
    text = pairwise.analyse(base)
    assert "The Wilcoxon tests are not computed because scipy is not " \
           "installed." in text
    assert "Nemenyi critical difference" in text
    assert "| pair (a vs b)" not in text


def test_no_results(tmp_path):
    base = runner.resolve_base(str(tmp_path))
    text = pairwise.analyse(base)
    assert "No dataset has a result of every configuration." in text


def test_command_line(base, tmp_path):
    out = tmp_path / "pairwise.md"
    assert pairwise.main(["--root", str(base.parent), "--output",
                          str(out)]) == 0
    assert out.read_text(encoding="utf8") == pairwise.analyse(base)
    # every repeat of the manifest (3) is expected with --repeats 3
    assert pairwise.main(["--root", str(base.parent), "--repeats", "3",
                          "--output", str(out)]) == 0
    assert "No dataset has a result" in out.read_text(encoding="utf8")
    with pytest.raises(SystemExit):
        pairwise.main(["--root", str(base.parent), "--repeats", "0"])


def test_the_readme_names_the_script_and_its_options():
    readme = (SCRIPTS / "README.md").read_text()
    assert "`pairwise.py`" in readme
    assert "### Pairwise tests and the regression default" in readme
    out = subprocess.run([sys.executable, str(SCRIPTS / "pairwise.py"),
                          "--help"], stdout=subprocess.PIPE,
                         check=True).stdout.decode()
    for option in set(re.findall(r"--[a-z][a-z-]*", out)):
        if option != "--help":
            assert option in readme, option
