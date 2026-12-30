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
"""The named configurations of the regression experiments.

A configuration is a dictionary of engine parameters (the ``params`` of
``EvoDAGRegressor``) that differ from the regression file
``EvoDAG/conf/default_parameters_r.json``. ``default`` is the file itself
without a time limit; the other names follow ``benchmarks/ecj2022/configs.py``:
``<parent>-<negative>[--<first>][-all]``, the parent selection (``fit``
fitness, ``rnd`` random, ``agr`` agreement, ``sim`` cosine, ``prs`` Pearson,
``ads`` angle), the negative selection (``fit`` or ``rnd``), the selection of
the first parent when it is not ``rnd``, and ``-all`` when the heuristic is
applied to every function. They are the configurations of
``benchmarks/ecj2022/configs.py`` but ``nvs-rnd``: novelty search is not
implemented in regression. In regression the agreement compares the signs of
the outputs.

>>> CONFIGS["ads-fit--fit"]["selection"], CONFIGS["ads-fit--fit"]["first_selection"]
('angle', 'fitness')
>>> params_for("default")["popsize"], params_for("default")["time_limit"]
(4000, None)

:data:`POWMUL_CONFIGS` holds ``prs-fit-pow``, the default ``prs-fit`` with
``Mul`` replaced by the opt-in ``PowMul`` of the same arity (20). It is kept
apart from :data:`CONFIGS` so that ``summary.py``, ``pairwise.py`` and
``compare.py``, which list their systems from :data:`CONFIGS`, and the numbers
copied from them do not change; ``benchmarks/powmul/report.py`` compares it
with ``prs-fit``. :func:`params_for`, ``run.py`` and ``submit.py`` accept the
names of both (:data:`ALL_CONFIGS`).

>>> sorted(set(params_for("prs-fit-pow").items()) ^ set(params_for("prs-fit").items()))
[('Mul', 0), ('Mul', 20), ('PowMul', 20)]
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REGRESSION_FILE = (HERE.parents[1] / "EvoDAG" / "conf"
                   / "default_parameters_r.json")

# keys of the file that the estimator does not accept in ``params``
RESERVED = ("seed", "classifier")
# keyword arguments of every selection configuration (as in ecj2022)
SELECTION_COMMON = dict(random_generations=0, time_limit=None)
# replace the population, the early stopping and the members in --quick mode
QUICK = dict(popsize=50, early_stopping_rounds=50)
QUICK_MEMBERS = 3
MEMBERS = 30

PARENT = {"fit": "fitness", "rnd": "random", "agr": "agreement",
          "sim": "cosine", "prs": "pearson", "ads": "angle"}
FIRST = {"rnd": "random", "fit": "fitness"}

# (name, parent, negative, first, functions); the eight of the campaign of
# repeat 0 first, then the twelve added by a review fix (fix-1, after that
# campaign) in the order of benchmarks/ecj2022/configs.py, so that the task
# files of the first eight do not change
_ROWS = [
    ("fit-fit", "fit", "fit", "rnd", "tailored"),
    ("rnd-rnd", "rnd", "rnd", "rnd", "tailored"),
    ("sim-rnd", "sim", "rnd", "rnd", "tailored"),
    ("sim-fit", "sim", "fit", "rnd", "tailored"),
    ("prs-rnd", "prs", "rnd", "rnd", "tailored"),
    ("prs-fit", "prs", "fit", "rnd", "tailored"),
    ("ads-rnd", "ads", "rnd", "rnd", "tailored"),
    ("ads-fit--fit", "ads", "fit", "fit", "tailored"),
    ("agr-rnd", "agr", "rnd", "rnd", "tailored"),
    ("agr-fit", "agr", "fit", "rnd", "tailored"),
    ("agr-rnd-all", "agr", "rnd", "rnd", "all"),
    ("agr-fit-all", "agr", "fit", "rnd", "all"),
    ("sim-rnd-all", "sim", "rnd", "rnd", "all"),
    ("sim-fit-all", "sim", "fit", "rnd", "all"),
    ("prs-rnd-all", "prs", "rnd", "rnd", "all"),
    ("prs-fit-all", "prs", "fit", "rnd", "all"),
    ("agr-fit--fit", "agr", "fit", "fit", "tailored"),
    ("agr-rnd--fit", "agr", "rnd", "fit", "tailored"),
    ("ads-rnd-all", "ads", "rnd", "rnd", "all"),
    ("ads-fit--fit-all", "ads", "fit", "fit", "all"),
]


def _config(parent, negative, first, functions):
    return {**SELECTION_COMMON, "selection": PARENT[parent],
            "negative_selection": negative == "fit",
            "first_selection": FIRST[first],
            "heuristic_functions": functions}


CONFIGS = {"default": dict(time_limit=None)}
CONFIGS.update((name, _config(parent, negative, first, functions))
               for name, parent, negative, first, functions in _ROWS)

# the default (prs-fit) with Mul replaced by PowMul, compared with it by
# benchmarks/powmul/report.py; not in CONFIGS, so that the summaries, the
# pairwise tests, the comparison and the Performance page do not change
POWMUL_CONFIGS = {"prs-fit-pow": {**CONFIGS["prs-fit"], "Mul": 0,
                                  "PowMul": 20}}
# every name that params_for, run.py and submit.py accept
ALL_CONFIGS = {**CONFIGS, **POWMUL_CONFIGS}

# (name, module, class) of the scikit-learn regressors, default parameters;
# one missing from the installed scikit-learn is skipped by run.py
SKLEARN = [
    ("LinearRegression", "sklearn.linear_model", "LinearRegression"),
    ("Ridge", "sklearn.linear_model", "Ridge"),
    ("Lasso", "sklearn.linear_model", "Lasso"),
    ("ElasticNet", "sklearn.linear_model", "ElasticNet"),
    ("BayesianRidge", "sklearn.linear_model", "BayesianRidge"),
    ("KNeighbors", "sklearn.neighbors", "KNeighborsRegressor"),
    ("SVR", "sklearn.svm", "SVR"),
    ("LinearSVR", "sklearn.svm", "LinearSVR"),
    ("DecisionTree", "sklearn.tree", "DecisionTreeRegressor"),
    ("RandomForest", "sklearn.ensemble", "RandomForestRegressor"),
    ("ExtraTrees", "sklearn.ensemble", "ExtraTreesRegressor"),
    ("AdaBoost", "sklearn.ensemble", "AdaBoostRegressor"),
    ("GradientBoosting", "sklearn.ensemble", "GradientBoostingRegressor"),
    ("HistGradientBoosting", "sklearn.ensemble",
     "HistGradientBoostingRegressor"),
    ("MLP", "sklearn.neural_network", "MLPRegressor"),
    # the regression counterparts of two classifiers of benchmarks/raetsch.py,
    # added by a review fix after the campaign of repeat 0 (last, so that the
    # --regressor-index of the others does not change)
    ("SGD", "sklearn.linear_model", "SGDRegressor"),
    ("PassiveAggressive", "sklearn.linear_model",
     "PassiveAggressiveRegressor"),
]
SKLEARN_NAMES = [name for name, _, _ in SKLEARN]

# classifier of benchmarks/raetsch.py -> its regressor in SKLEARN, or None
# when scikit-learn has no regression counterpart
CLASSIFIER_COUNTERPARTS = {
    "LogisticRegression": "LinearRegression", "SGD": "SGD",
    "Perceptron": None, "PassiveAggressive": "PassiveAggressive",
    "SVC": "SVR", "LinearSVC": "LinearSVR", "KNeighbors": "KNeighbors",
    "NearestCentroid": None, "GaussianNB": None, "BernoulliNB": None,
    "DecisionTree": "DecisionTree", "RandomForest": "RandomForest",
    "ExtraTrees": "ExtraTrees", "AdaBoost": "AdaBoost",
    "GradientBoosting": "GradientBoosting", "MLP": "MLP"}
# what replaces a regressor that the installed scikit-learn no longer has:
# (module, class, parameters); PassiveAggressiveRegressor is deprecated in
# scikit-learn 1.8 and removed in 1.10, which names this equivalent
FALLBACK = {
    "PassiveAggressive": ("sklearn.linear_model", "SGDRegressor",
                          dict(loss="epsilon_insensitive", penalty=None,
                               learning_rate="pa1", eta0=1.0)),
}


def regression_file():
    """The parameters of ``default_parameters_r.json`` without the keys that
    ``EvoDAGRegressor`` does not accept in ``params`` (``seed`` is its
    ``random_state``)."""
    with open(REGRESSION_FILE) as fpt:
        params = json.load(fpt)
    for key in RESERVED:
        params.pop(key, None)
    return params


def params_for(config, quick=False):
    """The ``params`` of ``EvoDAGRegressor`` for a configuration: the
    regression file, then the configuration, then :data:`QUICK` when
    ``quick``. A ``time_limit`` of ``None`` there means no limit."""
    if config not in ALL_CONFIGS:
        raise ValueError("unknown configuration %r; choose among %s"
                         % (config, sorted(ALL_CONFIGS)))
    params = regression_file()
    params.update(ALL_CONFIGS[config])
    if quick:
        params.update(QUICK)
    return params


def n_members(quick=False):
    "Members of the ensemble"
    return QUICK_MEMBERS if quick else MEMBERS
