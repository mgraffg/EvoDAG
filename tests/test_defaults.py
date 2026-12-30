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
"""The defaults of classification are the configuration ``rnd-rnd`` of the
selection experiments, the best ranked with the scikit-learn interface: the
parents and the individual that leaves are chosen at random (no heuristic)
and macro-F1 is the fitness. The keys of the heuristics that the file keeps
(``first_selection`` and ``heuristic_functions``) are not read while
``selection`` is ``"random"``. The defaults of regression are the
configuration ``prs-fit`` of the regression experiments (Pearson parent
selection, negative selection by tournament), adopted by the maintainer after
the pairwise tests of ``benchmarks/regression/`` (review fix-2 of issues #107
and #108). The engine's own keyword defaults keep the tournaments on
fitness."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from EvoDAG import EvoDAG, RGP
from EvoDAG.model import EvoDAG as SingleModel, EvoDAGE

CONF = Path(__file__).resolve().parents[1] / "EvoDAG" / "conf"
# the keys of the classification file that make it ``rnd-rnd`` (the keys
# of ``CONFIGS["rnd-rnd"]`` and those of the experiments that every
# configuration shares)
RND_RND = dict(selection="random", negative_selection=False,
               fitness_function="macro-F1", random_generations=0)
# the keys of the heuristics that the file keeps; ``selection="random"``
# does not read them
HEURISTIC_KEYS = dict(first_selection="random",
                      heuristic_functions="tailored")
FILE_KEYS = {**RND_RND, **HEURISTIC_KEYS}
SELECTION_KEYS = ("selection", "first_selection", "heuristic_functions",
                  "orthogonal_selection", "negative_selection")
# (selection, negative_selection) of an engine
DEFAULT = ("random", False)
CLASSIC = (None, True)
# the keys of the regression file that make it ``prs-fit`` (the keys of
# ``CONFIGS["prs-fit"]`` of ``benchmarks/regression/configs.py`` but
# ``time_limit``, plus the fitness)
PRS_FIT = dict(selection="pearson", negative_selection=True,
               first_selection="random", heuristic_functions="tailored",
               random_generations=0, fitness_function="RSE")
REGRESSION = ("pearson", True)


def load(name):
    with open(CONF / name) as fpt:
        return json.load(fpt)


def selection(engine):
    return engine._selection, engine._negative_selection


def problem(n=60):
    rng = np.random.RandomState(0)
    X = rng.randn(n, 3)
    return X, (X[:, 0] > 0).astype(int)


@pytest.fixture
def constructed(monkeypatch):
    "Selection of every engine that is built, in order"
    seen = []
    original = EvoDAG.__init__

    def record(self, *args, **kwargs):
        original(self, *args, **kwargs)
        # the helpers that only read the function set build an engine with no
        # arguments at all; the engines that are fitted are built by ``init``
        if kwargs:
            seen.append(selection(self))
    monkeypatch.setattr(EvoDAG, "__init__", record)
    return seen


def test_default_files():
    classification = load("default_parameters.json")
    for key, value in FILE_KEYS.items():
        assert classification[key] == value, key
    assert "orthogonal_selection" not in classification
    regression = load("default_parameters_r.json")
    for key, value in PRS_FIT.items():
        assert regression[key] == value, key
    assert "orthogonal_selection" not in regression
    assert regression["time_limit"] == 3600
    space = load("parameter_values.json")
    for key in ("selection", "first_selection", "heuristic_functions",
                "negative_selection", "fitness_function"):
        assert space[key] == [FILE_KEYS[key]], key
    assert "orthogonal_selection" not in space


def test_init_reads_every_key_of_rnd_rnd():
    engine = RGP.init()
    assert engine._selection == "random"
    assert engine._first_selection == "random"
    assert engine._heuristic_functions == "tailored"
    assert engine._negative_selection is False
    assert engine._fitness_function == "macro-F1"
    assert engine._random_generations == 0
    assert engine._orthogonal_selection is False


def test_the_defaults_fit_like_rnd_rnd_written_out():
    X, y = problem(120)
    kw = dict(popsize=30, early_stopping_rounds=30, time_limit=None, seed=0)
    a = SingleModel(**kw).fit(X, y).decision_function(X)
    b = SingleModel(**kw, **RND_RND).fit(X, y).decision_function(X)
    assert np.array_equal(np.array(a), np.array(b))
    # the heuristic keys of the file are not read with selection="random"
    c = SingleModel(**kw, first_selection="fitness",
                    heuristic_functions="all").fit(X, y).decision_function(X)
    assert np.array_equal(np.array(a), np.array(c))


def test_agr_rnd_is_asked_for_explicitly():
    engine = RGP.init(selection="agreement")
    assert selection(engine) == ("agreement", False)
    assert engine._first_selection == "random"
    assert engine._heuristic_functions == "tailored"
    assert selection(SingleModel(selection="agreement")._m) == (
        "agreement", False)


def test_init_classifier_and_regressor():
    assert selection(RGP.init()) == DEFAULT
    assert selection(RGP.init(classifier=False)) == REGRESSION


def test_single_model_classifier_and_regressor():
    assert selection(SingleModel()._m) == DEFAULT
    assert selection(SingleModel(classifier=False)._m) == REGRESSION


def test_constructor_defaults():
    # the constructor keeps the classical selection; its fitness is the
    # macro-F1 of the classification file
    engine = EvoDAG()
    assert selection(engine) == CLASSIC
    assert engine._orthogonal_selection is False
    assert engine._fitness_function == "macro-F1"
    assert engine._random_generations == 0


def test_keywords_override_the_file():
    engine = RGP.init(selection="fitness", negative_selection=True)
    assert selection(engine) == ("fitness", True)
    # ``selection=None`` gives the legacy booleans back
    engine = RGP.init(selection=None, orthogonal_selection=True)
    assert engine._selection is None and engine._orthogonal_selection is True
    engine = RGP.init(classifier=False, selection="random",
                      negative_selection=False)
    assert selection(engine) == DEFAULT


def test_a_parameters_file_replaces_the_defaults(tmp_path):
    fname = tmp_path / "params.json"
    fname.write_text(json.dumps({"popsize": 20}))
    engine = RGP.init(params_fname=str(fname))
    assert selection(engine) == CLASSIC
    assert engine._fitness_function == "macro-F1"


def test_ensemble_members_use_the_defaults(constructed):
    X, y = problem()
    EvoDAGE(n_estimators=2, popsize=20, early_stopping_rounds=20).fit(X, y)
    assert constructed == [DEFAULT] * 2
    del constructed[:]
    EvoDAGE(n_estimators=2, popsize=20, early_stopping_rounds=20,
            selection="fitness", negative_selection=True).fit(X, y)
    assert constructed == [("fitness", True)] * 2


def test_ensemble_regressor_uses_prs_fit(constructed):
    X, y = problem()
    EvoDAGE(n_estimators=2, classifier=False, popsize=20,
            early_stopping_rounds=20).fit(X, X[:, 0] + X[:, 1])
    assert constructed == [REGRESSION] * 2


def test_regression_engines_read_every_key_of_prs_fit():
    engines = [RGP.init(classifier=False), SingleModel(classifier=False)._m]
    sklearn = pytest.importorskip("sklearn")
    del sklearn
    from EvoDAG import EvoDAGRegressor, EnsembleRegressor
    engines.append(EvoDAGRegressor()._engine())
    ensemble = EnsembleRegressor(EvoDAGRegressor(), n_estimators=2)
    engines.append(ensemble.estimator._engine())
    for engine in engines:
        assert engine._selection == "pearson"
        assert engine._negative_selection is True
        assert engine._first_selection == "random"
        assert engine._heuristic_functions == "tailored"
        assert engine._random_generations == 0
        assert engine._fitness_function == "RSE"
        assert engine._orthogonal_selection is False


def test_the_regression_defaults_fit_like_prs_fit_of_the_experiments():
    pytest.importorskip("sklearn")
    import importlib.util
    from EvoDAG import EvoDAGRegressor, EnsembleRegressor
    path = (Path(__file__).resolve().parents[1] / "benchmarks" /
            "regression" / "configs.py")
    spec = importlib.util.spec_from_file_location("defaults_reg_configs",
                                                  path)
    configs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(configs)
    rng = np.random.RandomState(1)
    X = rng.randn(150, 3)
    y = X[:, 0] * X[:, 1] + np.sin(X[:, 2])
    small = dict(popsize=30, early_stopping_rounds=30)
    params = configs.params_for("prs-fit")
    params.update(small)
    a = EvoDAGRegressor(params=dict(small, time_limit=None),
                        random_state=3).fit(X, y).predict(X)
    b = EvoDAGRegressor(params=params, random_state=3).fit(X, y).predict(X)
    assert np.array_equal(a, b)
    # the old default (tournaments on fitness, random_generations 1) differs
    c = EvoDAGRegressor(params=dict(small, time_limit=None, selection=None,
                                    random_generations=1),
                        random_state=3).fit(X, y).predict(X)
    assert not np.array_equal(a, c)
    e1 = EnsembleRegressor(EvoDAGRegressor(params=dict(small, time_limit=None)),
                           n_estimators=2).fit(X, y).predict(X)
    e2 = EnsembleRegressor(EvoDAGRegressor(params=params),
                           n_estimators=2).fit(X, y).predict(X)
    assert np.array_equal(e1, e2)


def write_csv(path, X, y):
    with open(path, "w") as fpt:
        for x, v in zip(X, y):
            fpt.write(",".join(map(str, x.tolist() + [v])) + "\n")


@pytest.mark.parametrize("task, expected", [("-C", DEFAULT),
                                            ("-R", REGRESSION)])
def test_command_line_train(task, expected, tmp_path, monkeypatch,
                            constructed):
    from EvoDAG.command_line import train
    X, y = problem()
    fname = tmp_path / "train.csv"
    write_csv(fname, X, y)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "EvoDAG-train", task, "-n", "2", "-m", "model.gz", "--kw",
        '{"popsize": 20, "early_stopping_rounds": 20}', str(fname)])
    train()
    assert constructed == [expected] * 2


@pytest.mark.parametrize("task, expected", [("-C", FILE_KEYS),
                                            ("-R", PRS_FIT)])
def test_parameter_search_samples(task, expected, tmp_path, monkeypatch):
    from EvoDAG.command_line import params
    X, y = problem()
    fname = tmp_path / "train.csv"
    write_csv(fname, X, y)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "EvoDAG-params", task, "-r", "2", "-p", "20", "-e", "20",
        "--only-paramsfiles", "-P", "configs", str(fname)])
    params()
    files = sorted((tmp_path / "configs").glob("*_params.json"))
    assert files
    for path in files:
        configuration = json.loads(path.read_text())
        assert "orthogonal_selection" not in configuration
        for key in ("selection", "first_selection", "heuristic_functions",
                    "negative_selection"):
            assert configuration[key] == expected[key], key


def test_powmul_is_opt_in_and_used_by_no_default():
    """``PowMul`` is only available: no default file, random search space,
    constructor default, engine, model, ensemble member, estimator or
    benchmark configuration uses it (review fix-1, found after issue #1)."""
    import importlib.util
    from EvoDAG.node import PowMul
    from EvoDAG.utils import RandomParameterSearch
    for name in ("default_parameters.json", "default_parameters_r.json",
                 "parameter_values.json"):
        assert "PowMul" not in json.loads((CONF / name).read_text())
    assert PowMul not in EvoDAG()._function_set
    engines = [RGP.init(), RGP.init(classifier=False), SingleModel()._m,
               SingleModel(classifier=False)._m]
    for classifier in (True, False):
        ensemble = EvoDAGE(n_estimators=2, classifier=classifier)
        engines += [SingleModel(**params)._m for params in ensemble._m._evodags]
    try:
        import sklearn  # noqa: F401
    except ImportError:
        pass
    else:
        from EvoDAG import EvoDAGClassifier, EvoDAGRegressor
        engines += [EvoDAGClassifier()._engine(), EvoDAGRegressor()._engine()]
    assert len(engines) >= 8
    for engine in engines:
        assert PowMul not in engine.function_set
    from test_command_line import default_nargs
    try:
        for params in RandomParameterSearch(npoints=50, seed=0):
            assert "PowMul" not in params
            args = RandomParameterSearch.process_params(params)
            assert PowMul not in args["function_set"]
    finally:
        default_nargs()  # process_params sets the nargs of the classes
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    for path, name in [("ecj2022", "rnd-rnd-pow"), ("regression", "prs-fit-pow")]:
        spec = importlib.util.spec_from_file_location(
            "configs_for_powmul_%s" % path, root / path / "configs.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert name not in module.CONFIGS
        assert all("PowMul" not in c for c in module.CONFIGS.values())
