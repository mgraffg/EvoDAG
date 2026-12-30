"""Tests of ``benchmarks/regression/configs.py`` and ``run.py``. No network
and no Slurm: everything is written in ``tmp_path`` (``--root`` points there)
on a tiny synthetic dataset in the format of ``datasets.py``."""
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "benchmarks" / "regression"

# the members are forked processes, as on the cluster
pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="the experiment scripts need a POSIX platform")


def load(name, filename):
    "A script of benchmarks/regression loaded by path under a unique name"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


runner = load("regression_run", "run.py")
configs = runner.configs
datasets = runner.datasets


def make_dataset(base, name="toy", n=60, n_repeats=2, n_folds=2, seed=0):
    """A prepared dataset (``X`` with a missing value, ``y``, ``test_fold``)
    and its manifest entry; returns the entry."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, 3)
    y = 2 * X[:, 0] - X[:, 1] + 0.1 * rng.randn(n)
    X[3, 2] = np.nan
    test_fold = np.array([rng.permutation(np.arange(n) % n_folds)
                          for _ in range(n_repeats)], dtype=np.int16)
    data = Path(base) / "data"
    data.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data / (name + ".npz"), X=X, y=y, test_fold=test_fold,
                        feature_names=np.array(["a", "b", "c"]),
                        categorical=np.zeros(3, dtype=bool))
    entry = {"name": name, "n_examples": n, "n_variables": 3,
             "n_repeats": n_repeats, "n_folds": n_folds}
    path = data / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else []
    manifest = [e for e in manifest if e["name"] != name] + [entry]
    path.write_text(json.dumps(manifest))
    return entry


@pytest.fixture
def base(tmp_path):
    "``<tmp_path>/regression`` with the dataset ``toy``"
    base = runner.resolve_base(str(tmp_path))
    make_dataset(base)
    return base


def quiet(*args):
    pass


def stamps(directory):
    return {p.name: p.stat().st_mtime_ns for p in Path(directory).iterdir()}


# -- configurations --------------------------------------------------------

# the eight configurations of the campaign of repeat 0, as they were before
# the twelve others were added (review fix-1): their parameters must not change
FIRST_EIGHT = {
    "fit-fit": ("fitness", True, "random"),
    "rnd-rnd": ("random", False, "random"),
    "sim-rnd": ("cosine", False, "random"),
    "sim-fit": ("cosine", True, "random"),
    "prs-rnd": ("pearson", False, "random"),
    "prs-fit": ("pearson", True, "random"),
    "ads-rnd": ("angle", False, "random"),
    "ads-fit--fit": ("angle", True, "fitness"),
}


def load_ecj2022_configs():
    "``benchmarks/ecj2022/configs.py`` loaded by path"
    name = "ecj2022_configs_for_regression_tests"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "benchmarks" / "ecj2022" / "configs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_the_configurations_of_classification_but_novelty_search():
    assert list(configs.CONFIGS) == [
        "default", "fit-fit", "rnd-rnd", "sim-rnd", "sim-fit", "prs-rnd",
        "prs-fit", "ads-rnd", "ads-fit--fit",
        "agr-rnd", "agr-fit", "agr-rnd-all", "agr-fit-all", "sim-rnd-all",
        "sim-fit-all", "prs-rnd-all", "prs-fit-all", "agr-fit--fit",
        "agr-rnd--fit", "ads-rnd-all", "ads-fit--fit-all"]
    assert configs.CONFIGS["default"] == {"time_limit": None}
    # the first eight are unchanged
    for name, (selection, negative, first) in FIRST_EIGHT.items():
        assert configs.CONFIGS[name] == dict(
            random_generations=0, time_limit=None, selection=selection,
            negative_selection=negative, first_selection=first,
            heuristic_functions="tailored"), name
    assert configs.CONFIGS["agr-rnd--fit"] == dict(
        random_generations=0, time_limit=None, selection="agreement",
        negative_selection=False, first_selection="fitness",
        heuristic_functions="tailored")
    assert configs.CONFIGS["ads-fit--fit-all"] == dict(
        random_generations=0, time_limit=None, selection="angle",
        negative_selection=True, first_selection="fitness",
        heuristic_functions="all")
    for name, config in configs.CONFIGS.items():
        assert config.get("selection") != "novelty", name
        assert not name.startswith("nvs"), name
        if name != "default":
            assert config["heuristic_functions"] == (
                "all" if name.endswith("-all") else "tailored")
            assert config["random_generations"] == 0
            assert config["time_limit"] is None
            assert config["first_selection"] == (
                "fitness" if "--fit" in name else "random")
    assert configs.n_members() == 30 and configs.n_members(True) == 3


def test_every_configuration_is_one_of_classification():
    ecj = load_ecj2022_configs()
    regression = [name for name in configs.CONFIGS if name != "default"]
    for name in regression:
        assert name in ecj.CONFIGS, name
        # the keys that ecj2022 sets (fit-fit and rnd-rnd set neither
        # first_selection nor heuristic_functions there)
        for key, value in ecj.CONFIGS[name].items():
            assert configs.CONFIGS[name][key] == value, (name, key)
    assert [name for name in ecj.CONFIGS if name not in configs.CONFIGS] == [
        "nvs-rnd"]


def test_the_params_of_the_first_eight_did_not_change():
    regression = configs.regression_file()
    for name, (selection, negative, first) in FIRST_EIGHT.items():
        expected = dict(regression, random_generations=0, time_limit=None,
                        selection=selection, negative_selection=negative,
                        first_selection=first, heuristic_functions="tailored")
        assert configs.params_for(name) == expected, name


def test_params_for_merges_the_file_the_configuration_and_quick():
    with open(ROOT / "EvoDAG" / "conf" / "default_parameters_r.json") as fpt:
        regression = json.load(fpt)
    default = configs.params_for("default")
    expected = {k: v for k, v in regression.items()
                if k not in ("seed", "classifier")}
    expected["time_limit"] = None
    assert default == expected
    # review fix-2: the regression file is prs-fit since 0.20.0, so
    # "default" is prs-fit but for its time limit
    assert default["popsize"] == 4000 and default["random_generations"] == 0
    prs_fit = configs.params_for("prs-fit")
    assert default == prs_fit
    params = configs.params_for("sim-rnd")
    assert params["selection"] == "cosine" and params["popsize"] == 4000
    assert params["random_generations"] == 0
    assert params["fitness_function"] == regression["fitness_function"]
    for name in configs.CONFIGS:
        assert configs.params_for(name)["time_limit"] is None
        quick = configs.params_for(name, quick=True)
        assert quick["popsize"] == 50 and quick["early_stopping_rounds"] == 50
        assert quick["time_limit"] is None
    with pytest.raises(ValueError):
        configs.params_for("nvs-rnd")
    # the file is read every time: the result can be changed safely
    configs.params_for("default")["popsize"] = 1
    assert configs.params_for("default")["popsize"] == 4000


def test_every_configuration_fits_a_regressor():
    pytest.importorskip("sklearn")
    from EvoDAG.estimators import EvoDAGRegressor
    rng = np.random.RandomState(0)
    X = rng.randn(40, 3)
    y = X[:, 0] - X[:, 1]
    for name in configs.CONFIGS:
        member = EvoDAGRegressor(random_state=0,
                                 params=configs.params_for(name, True))
        assert member.fit(X, y).predict(X).shape == (40,), name


def test_the_scikit_learn_regressors():
    assert len(configs.SKLEARN) == 17
    assert len(set(configs.SKLEARN_NAMES)) == 17
    assert configs.SKLEARN_NAMES[0] == "LinearRegression"
    assert "MLP" in configs.SKLEARN_NAMES
    # the two added by review fix-2 are last: the positions of the 15 that
    # ran in the campaign of repeat 0 do not change
    assert configs.SKLEARN_NAMES[15:] == ["SGD", "PassiveAggressive"]


def test_every_classifier_with_a_counterpart_has_its_regressor():
    """The regressors include the counterpart of every scikit-learn
    classifier of the classification experiments (review fix-2)"""
    spec = importlib.util.spec_from_file_location(
        "raetsch_for_regression_test", ROOT / "benchmarks" / "raetsch.py")
    raetsch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(raetsch)
    classifiers = [name for name, _, _ in raetsch.SKLEARN]
    assert set(configs.CLASSIFIER_COUNTERPARTS) == set(classifiers)
    without = sorted(c for c, r in configs.CLASSIFIER_COUNTERPARTS.items()
                     if r is None)
    assert without == ["BernoulliNB", "GaussianNB", "NearestCentroid",
                       "Perceptron"]
    for classifier, regressor in configs.CLASSIFIER_COUNTERPARTS.items():
        if regressor is not None:
            assert regressor in configs.SKLEARN_NAMES, classifier
    # the regressors with no classifier in the list
    assert sorted(set(configs.SKLEARN_NAMES) - set(
        configs.CLASSIFIER_COUNTERPARTS.values())) == [
        "BayesianRidge", "ElasticNet", "HistGradientBoosting", "Lasso",
        "Ridge"]


@pytest.mark.parametrize("removed", [False, True])
def test_the_new_regressors_fit_without_warnings(base, monkeypatch, removed):
    # review fix-6: the class of PassiveAggressive depends on the installed
    # scikit-learn (PassiveAggressiveRegressor is removed in 1.10, and then
    # the fallback SGDRegressor runs); the test runs both situations
    sk = pytest.importorskip("sklearn")
    import warnings
    import sklearn.linear_model as linear_model
    if removed:
        monkeypatch.delattr(linear_model, "PassiveAggressiveRegressor",
                            raising=False)
    has_pa = hasattr(linear_model, "PassiveAggressiveRegressor")
    data = runner.load_data(base, "toy")
    X_train, X_test, y_train, _ = datasets.split(data, 0, 0)
    expected = {"SGD": "SGDRegressor",
                "PassiveAggressive": ("PassiveAggressiveRegressor" if has_pa
                                      else "SGDRegressor")}
    for name, cls in expected.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            estimator = runner.make_regressor(name)
            with runner.quiet_deprecation():
                estimator.fit(X_train, y_train)
        assert runner.regressor_class(estimator) == cls, sk.__version__
        regressor = estimator.steps[-1][1]
        assert regressor.random_state == 0
        if name == "PassiveAggressive" and not has_pa:
            params = regressor.get_params()
            assert (params["loss"], params["penalty"],
                    params["learning_rate"], params["eta0"]) == (
                "epsilon_insensitive", None, "pa1", 1.0)
        assert estimator.predict(X_test).shape == (len(X_test),)


def test_the_fallback_of_a_removed_regressor(monkeypatch):
    pytest.importorskip("sklearn")
    import sklearn.linear_model as linear_model
    monkeypatch.delattr(linear_model, "PassiveAggressiveRegressor",
                        raising=False)
    estimator = runner.make_regressor("PassiveAggressive")
    regressor = estimator.steps[-1][1]
    assert runner.regressor_class(estimator) == "SGDRegressor"
    params = regressor.get_params()
    assert (params["loss"], params["penalty"], params["learning_rate"],
            params["eta0"], params["random_state"]) == (
        "epsilon_insensitive", None, "pa1", 1.0, 0)


# -- measures and locations ------------------------------------------------

def test_measures():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    hy = np.array([1.0, 2.0, 2.0, 6.0])
    assert runner.rmse(y, hy) == pytest.approx(np.sqrt(5 / 4))
    assert runner.mae(y, hy) == pytest.approx(3 / 4)
    assert runner.r2(y, hy) == pytest.approx(1 - 5 / 5)
    assert runner.r2([2, 2], [2, 2]) == 1.0
    assert runner.r2([2, 2], [1, 2]) == 0.0
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.RandomState(3)
    a, b = rng.randn(30), rng.randn(30)
    assert runner.r2(a, b) == pytest.approx(metrics.r2_score(a, b))
    assert runner.mae(a, b) == pytest.approx(
        metrics.mean_absolute_error(a, b))


def test_the_ensemble_is_the_median_of_the_finite_members():
    predictions = np.array([[1.0, 2.0], [3.0, np.inf], [5.0, 6.0],
                            [2.0, 3.0]])
    # the second member is left out: the median of 1, 5, 2 and of 2, 6, 3
    assert runner.ensemble_prediction(predictions).tolist() == [2.0, 3.0]
    # no member is finite: the median of all of them
    assert np.isnan(runner.ensemble_prediction([[np.nan, 1.0]])[0])


def test_resolve_base(tmp_path, monkeypatch):
    monkeypatch.delenv("EVODAG_EXPERIMENTS", raising=False)
    assert runner.resolve_base(str(tmp_path)) == tmp_path / "regression"
    assert runner.resolve_base(None, {"EVODAG_EXPERIMENTS": "x"}) == Path(
        "x") / "regression"
    assert runner.resolve_base() == ROOT / "experiments" / "regression"
    assert runner.unit_dir("b", "d", "rnd-rnd", 1, 3, True) == Path(
        "b") / "results-quick" / "d" / "rnd-rnd" / "r1-f3"


def test_folds_of_and_select_folds(base):
    folds = runner.folds_of(runner.load_data(base, "toy"))
    assert folds == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert runner.select_folds(folds, repeats=1) == [(0, 0), (0, 1)]
    assert runner.select_folds(folds, repeat=1, fold=0) == [(1, 0)]


def test_thread_variables_are_set_to_one():
    env = {k: v for k, v in os.environ.items()
           if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS")}
    code = ("import os, importlib.util as u; s = u.spec_from_file_location("
            "'r', %r); m = u.module_from_spec(s); s.loader.exec_module(m); "
            "print([os.environ[k] for k in ('OMP_NUM_THREADS', "
            "'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')])"
            % str(SCRIPTS / "run.py"))
    out = subprocess.run([sys.executable, "-c", code], env=env, check=True,
                         stdout=subprocess.PIPE).stdout.decode()
    assert out.strip() == "['1', '1', '1']"


def test_a_missing_dataset_is_an_error(base):
    with pytest.raises(FileNotFoundError):
        runner.run_evodag_unit(base, "nothing", "default", 0, 0, log=quiet)


# -- the EvoDAG unit -------------------------------------------------------

def test_quick_unit_files_result_and_resume(base, monkeypatch):
    pytest.importorskip("sklearn")
    from EvoDAG.estimators import EvoDAGRegressor
    assert runner.run_evodag_unit(base, "toy", "rnd-rnd", 1, 0, workers=2,
                                  quick=True, log=quiet) == 0
    directory = base / "results-quick" / "toy" / "rnd-rnd" / "r1-f0"
    X_train, X_test, y_train, y_test = datasets.split(
        runner.load_data(base, "toy"), 1, 0)
    params = configs.params_for("rnd-rnd", quick=True)
    hy_members = []
    for i in range(3):
        info = json.loads((directory / ("member-%d.json" % i)).read_text())
        assert info["seed"] == i and info["fit_seconds"] > 0
        assert info["size"] > 0 and "height" in info
        assert info["max_rss_kb"] > 0 and "host" in info
        assert not (directory / ("member-%d.model.gz" % i)).exists()
        with np.load(directory / ("member-%d.npz" % i)) as stored:
            assert set(stored.files) == {"hy_test", "hy_train"}
            # the member is the one fitted on the rows of split()
            member = EvoDAGRegressor(random_state=i, params=params).fit(
                X_train, y_train)
            assert np.allclose(stored["hy_test"], member.predict(X_test))
            assert np.allclose(stored["hy_train"], member.predict(X_train))
            hy_members.append(stored["hy_test"])
    hy = np.median(hy_members, axis=0)
    with np.load(directory / "predictions.npz") as stored:
        assert np.array_equal(stored["y_test"], y_test)
        assert np.allclose(stored["hy"], hy)
    result = json.loads((directory / "result.json").read_text())
    assert result["interface"] == "sklearn" and result["members"] == 3
    assert (result["dataset"], result["config"], result["repeat"],
            result["fold"]) == ("toy", "rnd-rnd", 1, 0)
    assert result["quick"] is True
    assert result["rmse"] == pytest.approx(runner.rmse(y_test, hy))
    assert result["mae"] == pytest.approx(runner.mae(y_test, hy))
    assert result["r2"] == pytest.approx(runner.r2(y_test, hy))
    assert result["members_rmse_mean"] == pytest.approx(
        np.mean([runner.rmse(y_test, h) for h in hy_members]))
    assert result["n_train"] == len(y_train) == 30
    assert result["n_test"] == len(y_test) == 30
    assert result["params"] == params
    assert set(result["environment"]) >= {"evodag", "numpy", "python",
                                          "host", "git_commit", "git_dirty",
                                          "scikit-learn"}
    # a second run fits nothing
    before = stamps(directory)

    def fail(self, *args, **kwargs):
        raise AssertionError("fit was called")
    monkeypatch.setattr(EvoDAGRegressor, "fit", fail)
    assert runner.main(["--dataset", "toy", "--config", "rnd-rnd",
                        "--repeat", "1", "--fold", "0", "--quick",
                        "--root", str(base.parent)]) == 0
    assert stamps(directory) == before
    monkeypatch.undo()
    # removing a member and the result refits that member only
    (directory / "member-1.json").unlink()
    (directory / "result.json").unlink()
    assert runner.main(["--dataset", "toy", "--config", "rnd-rnd",
                        "--repeat", "1", "--fold", "0", "--quick",
                        "--root", str(base.parent), "--workers", "2"]) == 0
    after = stamps(directory)
    for name in ("member-0.json", "member-0.npz", "member-2.json",
                 "member-2.npz"):
        assert after[name] == before[name], name
    assert after["member-1.npz"] != before["member-1.npz"]
    again = json.loads((directory / "result.json").read_text())
    assert again["rmse"] == result["rmse"]


def test_a_result_with_other_members_is_not_done(base):
    directory = runner.unit_dir(base, "toy", "default", 0, 0, True)
    directory.mkdir(parents=True)
    (directory / "result.json").write_text(json.dumps(
        {"members": 2, "interface": "sklearn"}))
    assert not runner.result_has_members(directory / "result.json", 3)
    assert runner.result_has_members(directory / "result.json", 2)
    (directory / "result.json").write_text("{")
    assert not runner.result_has_members(directory / "result.json", 2)


def test_a_failing_member_leaves_an_error_file(base, monkeypatch):
    pytest.importorskip("sklearn")
    from EvoDAG.estimators import EvoDAGRegressor
    original = EvoDAGRegressor.fit

    def fit(self, X, y):
        if self.random_state == 1:
            raise RuntimeError("member one cannot fit")
        return original(self, X, y)
    # the members are forked: they see the patched class
    monkeypatch.setattr(EvoDAGRegressor, "fit", fit)
    assert runner.run_evodag_unit(base, "toy", "default", 0, 1, workers=3,
                                  quick=True, log=quiet) == 1
    directory = runner.unit_dir(base, "toy", "default", 0, 1, True)
    assert "member one cannot fit" in (
        directory / "member-1.error.txt").read_text()
    assert not (directory / "member-1.json").exists()
    assert (directory / "member-0.json").exists()
    assert (directory / "member-2.json").exists()
    assert not (directory / "result.json").exists()
    assert not (directory / "predictions.npz").exists()
    # once it works, the error goes away and the unit finishes
    monkeypatch.undo()
    assert runner.run_evodag_unit(base, "toy", "default", 0, 1, quick=True,
                                  log=quiet) == 0
    assert not (directory / "member-1.error.txt").exists()
    assert (directory / "result.json").exists()


def test_keep_models_and_members(base):
    pytest.importorskip("sklearn")
    import gzip
    import pickle
    assert runner.main(["--dataset", "toy", "--config", "fit-fit",
                        "--repeat", "0", "--fold", "0", "--quick",
                        "--members", "2", "--keep-models",
                        "--root", str(base.parent)]) == 0
    directory = runner.unit_dir(base, "toy", "fit-fit", 0, 0, True)
    assert sorted(p.name for p in directory.glob("member-*.json")) == [
        "member-0.json", "member-1.json"]
    with gzip.open(directory / "member-1.model.gz") as fpt:
        member = pickle.load(fpt)
    assert member.random_state == 1
    with np.load(directory / "member-1.npz") as stored:
        X_test = datasets.split(runner.load_data(base, "toy"), 0, 0)[1]
        assert np.allclose(member.predict(X_test), stored["hy_test"])
    assert json.loads((directory / "result.json").read_text())[
        "members"] == 2


def test_task_file_picks_the_unit(base, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(runner, "run_evodag_unit",
                        lambda *args: calls.append(args) or 0)
    task_file = tmp_path / "tasks.json"
    task_file.write_text(json.dumps([["default", 0, 1], ["ads-rnd", 1, 0]]))
    assert runner.main(["--dataset", "toy", "--task-file", str(task_file),
                        "--task-index", "1", "--root", str(tmp_path)]) == 0
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    assert runner.main(["--dataset", "toy", "--task-file", str(task_file),
                        "--quick", "--workers", "4",
                        "--root", str(tmp_path)]) == 0
    first, second = calls
    assert first[1:5] == ("toy", "ads-rnd", 1, 0)
    assert second[1:5] == ("toy", "default", 0, 1)
    assert second[5] == 4 and second[7] is True
    with pytest.raises(SystemExit):
        runner.main(["--dataset", "toy", "--config", "default",
                     "--root", str(tmp_path)])  # no repeat and fold
    with pytest.raises(SystemExit):
        runner.main(["--dataset", "toy", "--config", "nvs-rnd", "--repeat",
                     "0", "--fold", "0", "--root", str(tmp_path)])


# -- the scikit-learn unit -------------------------------------------------

def test_sklearn_unit_resumes_per_fold(base):
    pytest.importorskip("sklearn")
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    assert runner.run_sklearn_unit(base, "toy", quick=True,
                                   names=["Ridge", "DecisionTree"],
                                   log=quiet) == 0
    data = runner.load_data(base, "toy")
    for name in ("Ridge", "DecisionTree"):
        directory = base / "results-quick" / "toy" / "sklearn" / name
        assert sorted(p.name for p in directory.glob("*.json")) == [
            "r0-f0.json", "r0-f1.json", "r1-f0.json", "r1-f1.json"]
        for r, f in runner.folds_of(data):
            record = json.loads((directory / ("r%d-f%d.json" % (r, f)))
                                .read_text())
            assert record["regressor"] == name
            assert record["class"] == {
                "Ridge": "Ridge", "DecisionTree": "DecisionTreeRegressor"}[name]
            assert record["params"]["random_state"] == "0"
            assert (record["repeat"], record["fold"]) == (r, f)
            assert "hy" not in record and record["fit_seconds"] >= 0
            assert "scikit-learn" in record["environment"]
            X_train, X_test, y_train, y_test = datasets.split(data, r, f)
            assert record["n_train"] == len(y_train)
            with np.load(directory / ("r%d-f%d.npz" % (r, f))) as stored:
                assert np.array_equal(stored["y_test"], y_test)
                assert record["rmse"] == pytest.approx(
                    runner.rmse(y_test, stored["hy"]))
                assert record["r2"] == pytest.approx(
                    runner.r2(y_test, stored["hy"]))
                if name == "Ridge":
                    expected = make_pipeline(StandardScaler(), Ridge()).fit(
                        X_train, y_train).predict(X_test)
                    assert np.allclose(stored["hy"], expected)
    directory = base / "results-quick" / "toy" / "sklearn" / "Ridge"
    (directory / "r1-f0.json").unlink()
    before = stamps(directory)
    runner.run_sklearn_unit(base, "toy", quick=True, names=["Ridge"],
                            log=quiet)
    after = stamps(directory)
    assert "r1-f0.json" in after
    for name in ("r0-f0.json", "r0-f1.json", "r1-f1.json"):
        assert after[name] == before[name]


def test_sklearn_selection_on_the_command_line(base, capsys):
    pytest.importorskip("sklearn")
    root = str(base.parent)
    results = base / "results-quick" / "toy" / "sklearn"
    assert runner.main(["--dataset", "toy", "--sklearn", "--quick",
                        "--regressor-index", "1", "--repeat", "0",
                        "--fold", "1", "--root", root]) == 0
    assert [p.relative_to(results).as_posix()
            for p in results.rglob("*.json")] == [
        configs.SKLEARN_NAMES[1] + "/r0-f1.json"]
    assert runner.main(["--dataset", "toy", "--sklearn", "--quick",
                        "--regressors", "Lasso", "--repeats", "1",
                        "--root", root]) == 0
    assert sorted(p.name for p in (results / "Lasso").glob("*.json")) == [
        "r0-f0.json", "r0-f1.json"]
    with pytest.raises(SystemExit):
        runner.main(["--dataset", "toy", "--sklearn", "--regressors",
                     "Nothing", "--root", root])
    with pytest.raises(SystemExit):
        runner.main(["--dataset", "toy", "--sklearn", "--regressor-index",
                     "17", "--root", root])
    capsys.readouterr()


def test_sklearn_errors_and_timeouts_are_results(base, monkeypatch):
    pytest.importorskip("sklearn")

    class Sleeper:
        def fit(self, X, y):
            time.sleep(30)

    class Broken:
        def fit(self, X, y):
            raise ValueError("cannot fit this")

    def fake(name):
        return {"SVR": Sleeper(), "MLP": Broken(), "Lasso": None}[name]
    monkeypatch.setattr(runner, "make_regressor", fake)
    started = time.time()
    runner.run_sklearn_unit(base, "toy", quick=True,
                            timeout_hours=1 / 3600.,
                            names=["SVR", "MLP", "Lasso"], log=quiet,
                            repeat=0)
    assert time.time() - started < 25
    results = base / "results-quick" / "toy" / "sklearn"
    for fold in (0, 1):
        read = lambda n: json.loads(
            (results / n / ("r0-f%d.json" % fold)).read_text())
        assert read("SVR")["error"] == "timeout"
        assert "cannot fit this" in read("MLP")["error"]
    # a regressor that scikit-learn lacks is skipped
    assert not (results / "Lasso").exists()
    assert not list(results.rglob("*.npz"))
    # an error counts as done
    assert runner.pending_folds(base, "toy", "MLP", [(0, 0), (0, 1)],
                                True) == []


def test_make_regressor_is_a_scaled_pipeline():
    pytest.importorskip("sklearn")
    estimator = runner.make_regressor("RandomForest")
    assert [s for s, _ in estimator.steps] == ["standardscaler",
                                               "randomforestregressor"]
    assert estimator.get_params()["randomforestregressor__random_state"] == 0
    assert set(runner.available_regressors()) == set(configs.SKLEARN_NAMES)
    with pytest.raises(ValueError):
        runner.make_regressor("Nothing")


# -- the files of the repository -------------------------------------------

def test_the_readme_names_every_option_of_the_scripts():
    readme = (SCRIPTS / "README.md").read_text()
    for script in ("configs.py", "run.py", "submit.py"):
        assert "`%s`" % script in readme, script
    for script in ("run.py", "submit.py"):
        out = subprocess.run([sys.executable, str(SCRIPTS / script),
                              "--help"], stdout=subprocess.PIPE,
                             check=True).stdout.decode()
        for option in set(re.findall(r"--[a-z][a-z-]*", out)):
            if option != "--help":
                assert option in readme, (script, option)
    for name in configs.CONFIGS:
        assert "`%s`" % name in readme, name


def test_no_absolute_path_in_the_scripts():
    for path in SCRIPTS.glob("*"):
        if path.suffix in (".py", ".md"):
            assert "/" + "home" + "/" not in path.read_text(), path


# -- the PowMul configuration (issue #114) ---------------------------------

def test_powmul_configuration_is_the_default_with_powmul():
    assert list(configs.POWMUL_CONFIGS) == ["prs-fit-pow"]
    assert "prs-fit-pow" not in configs.CONFIGS
    assert len(configs.CONFIGS) == 21
    assert configs.ALL_CONFIGS == {**configs.CONFIGS, **configs.POWMUL_CONFIGS}
    expected = dict(configs.params_for("prs-fit"), Mul=0, PowMul=20)
    assert configs.params_for("prs-fit-pow") == expected
    assert configs.params_for("prs-fit-pow", quick=True)["popsize"] == 50
    # the classifier counterparts are not touched
    assert "prs-fit-pow" not in configs.CLASSIFIER_COUNTERPARTS


def test_powmul_quick_unit_uses_powmul_and_not_mul(base):
    pytest.importorskip("sklearn")
    import gzip
    import pickle
    from EvoDAG.node import Mul, PowMul
    try:
        assert runner.main(["--dataset", "toy", "--config", "prs-fit-pow",
                            "--repeat", "0", "--fold", "1", "--quick",
                            "--keep-models", "--root",
                            str(base.parent)]) == 0
        directory = base / "results-quick" / "toy" / "prs-fit-pow" / "r0-f1"
        result = json.loads((directory / "result.json").read_text())
        assert result["members"] == 3 and result["config"] == "prs-fit-pow"
        for i in range(3):
            with gzip.open(directory / ("member-%d.model.gz" % i)) as fpt:
                member = pickle.load(fpt)
            function_set = member._engine().function_set
            assert PowMul in function_set and Mul not in function_set
            assert not any(type(n) is Mul for n in member.model_._hist)
    finally:
        PowMul.nargs = 2
        Mul.nargs = 2
    with pytest.raises(SystemExit):
        runner.main(["--dataset", "toy", "--config", "nope", "--repeat", "0",
                     "--fold", "0", "--quick", "--root", str(base.parent)])
