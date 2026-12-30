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
"""Run one unit of the regression experiments on OpenML-CTR23.

    python benchmarks/regression/run.py --dataset forest_fires --config rnd-rnd --repeat 0 --fold 0
    python benchmarks/regression/run.py --dataset forest_fires --config rnd-rnd --repeat 0 --fold 0 --quick --workers 3
    python benchmarks/regression/run.py --dataset forest_fires --sklearn --regressors Ridge SVR

An EvoDAG unit is a dataset, a configuration of ``configs.py``, a repeat and
a fold of the dataset's OpenML task: 30 ``EvoDAGRegressor`` members (member
``i`` has ``random_state=i``) trained on the training rows of the fold as
``split`` of ``datasets.py`` gives them, combined as ``EnsembleRegressor``
does (the median of the finite member predictions). Its files are in
``<experiments>/regression/results[-quick]/<dataset>/<config>/r<repeat>-f<fold>/``:
``member-<i>.npz`` (``hy_test`` and ``hy_train``) and ``member-<i>.json``,
written last (its presence means that the member is done, so an interrupted
unit resumes at the missing members); ``member-<i>.model.gz`` only with
``--keep-models``; ``member-<i>.error.txt`` when a member fails. When every
member is done, ``predictions.npz`` (``y_test`` and the ensemble's ``hy``)
and ``result.json`` (RMSE, MAE and R² of the ensemble on the test rows); a
``result.json`` with a number of members other than the one asked for is not
a finished unit.

The scikit-learn unit (``--sklearn``) is a dataset and some regressors (all
by default, or ``--regressors``/``--regressor-index``): for every repeat and
fold without a result (``--repeats``, ``--repeat`` and ``--fold`` restrict
them), ``Pipeline(StandardScaler(), regressor)`` with default
parameters (``random_state=0`` when it has one) is fitted in a child process
and ``<dataset>/sklearn/<Name>/r<repeat>-f<fold>.json`` (and ``.npz`` with
``y_test`` and ``hy`` when the fit succeeded) is written; an error or a
timeout is recorded in the JSON and the fold counts as done.

Every fit uses one core: the BLAS and OpenMP thread variables are set to 1
before NumPy is imported.
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import gzip  # noqa: E402
import importlib  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import pickle  # noqa: E402
import platform  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent


def load_sibling(name, filename):
    """The script ``filename`` of this directory as the module ``name``
    (loaded by path once; the names are unique so that they never meet the
    modules of ``benchmarks/ecj2022/``, which have the same file names)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


configs = load_sibling("regression_configs", "configs.py")
datasets = load_sibling("regression_datasets", "datasets.py")

ENV_ROOT = datasets.ENV_ROOT
SKLEARN = configs.SKLEARN
DEFAULT_SKLEARN_TIMEOUT_HOURS = 24.0
# value of the ``interface`` field of the ``result.json`` of an EvoDAG unit
INTERFACE = "sklearn"


# -- locations -------------------------------------------------------------

def resolve_base(root=None, environ=None):
    """The directory of the regression files, ``<experiments>/regression``:
    ``<experiments>`` is ``root``, else ``EVODAG_EXPERIMENTS``, else
    ``experiments`` at the root of the repository (as ``datasets.py``)."""
    return datasets.resolve_root(root, environ)


def results_dir(base, quick=False):
    "Directory of the results (``results-quick`` in quick mode)"
    return Path(base) / ("results-quick" if quick else "results")


def fold_name(repeat, fold):
    "``r<repeat>-f<fold>``"
    return "r%d-f%d" % (repeat, fold)


def unit_dir(base, dataset, config, repeat, fold, quick=False):
    "Directory of the files of one EvoDAG unit"
    return (results_dir(base, quick) / dataset / config
            / fold_name(repeat, fold))


def sklearn_dir(base, dataset, name, quick=False):
    "Directory of the results of one scikit-learn regressor on a dataset"
    return results_dir(base, quick) / dataset / "sklearn" / name


# -- data and measures -----------------------------------------------------

def data_path(base, dataset):
    "The prepared ``.npz`` of a dataset"
    return Path(base) / "data" / (dataset + ".npz")


def load_data(base, dataset):
    """The arrays of a prepared dataset (``X``, ``y``, ``test_fold``) as a
    dictionary; a clear error when it is not prepared."""
    path = data_path(base, dataset)
    if not path.exists():
        raise FileNotFoundError(
            "%s does not exist: prepare the data with "
            "benchmarks/regression/datasets.py" % path)
    with np.load(path) as data:
        return {key: data[key] for key in ("X", "y", "test_fold")}


def folds_of(data):
    "The ``(repeat, fold)`` pairs of a prepared dataset, in order"
    test_fold = np.asarray(data["test_fold"])
    return [(r, int(f)) for r in range(test_fold.shape[0])
            for f in np.unique(test_fold[r]) if f >= 0]


def load_fold(base, dataset, repeat, fold):
    "``X_train, X_test, y_train, y_test`` of a fold (``datasets.split``)"
    return datasets.split(load_data(base, dataset), repeat, fold)


def rmse(y, hy):
    "Root of the mean squared error"
    y, hy = np.asarray(y, dtype=float), np.asarray(hy, dtype=float)
    return float(np.sqrt(np.mean((y - hy) ** 2)))


def mae(y, hy):
    "Mean absolute error"
    y, hy = np.asarray(y, dtype=float), np.asarray(hy, dtype=float)
    return float(np.mean(np.fabs(y - hy)))


def r2(y, hy):
    """Coefficient of determination, ``1 - SSE / SST``; with a constant ``y``
    it is 1 for a perfect prediction and 0 otherwise (as scikit-learn)."""
    y, hy = np.asarray(y, dtype=float), np.asarray(hy, dtype=float)
    sse = float(np.sum((y - hy) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    if sst == 0:
        return 1.0 if sse == 0 else 0.0
    return 1.0 - sse / sst


def ensemble_prediction(predictions):
    """The median, per example, of the member predictions (one row per
    member) whose values are all finite, or of every member when none is:
    the rule of ``EnsembleRegressor.predict``."""
    predictions = np.asarray(predictions, dtype=float)
    finite = np.isfinite(predictions).all(axis=1)
    if finite.any():
        predictions = predictions[finite]
    return np.median(predictions, axis=0)


# -- provenance and files --------------------------------------------------

def git_dirty():
    """Whether ``git status --porcelain`` prints anything; ``None`` if git
    fails."""
    try:
        done = subprocess.run(
            ["git", "status", "--porcelain"], cwd=HERE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60)
        if done.returncode != 0:
            return None
        return bool(done.stdout.decode().strip())
    except (OSError, subprocess.SubprocessError):
        return None


def git_commit():
    "``git rev-parse HEAD`` of the repository, ``unknown`` if it fails"
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=HERE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, timeout=30)
        text = done.stdout.decode().strip()
        return text if done.returncode == 0 and text else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def environment(sklearn=False):
    "Versions and machine, stored in every result"
    import EvoDAG
    env = {"evodag": EvoDAG.__version__, "numpy": np.__version__,
           "python": platform.python_version(), "host": socket.gethostname(),
           "git_commit": git_commit(), "git_dirty": git_dirty()}
    if sklearn:
        import sklearn as sk
        env["scikit-learn"] = sk.__version__
    return env


def write_atomic(path, data):
    "Write bytes to a temporary name in the same directory and rename it"
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fpt:
        fpt.write(data)
    os.replace(tmp, path)


def write_json(path, content):
    "Write a JSON file atomically"
    write_atomic(path, (json.dumps(content, indent=2) + "\n").encode("utf8"))


def write_npz(path, **arrays):
    "Write a compressed ``.npz`` atomically"
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    write_atomic(path, buffer.getvalue())


try:
    import resource  # noqa: E402
except ImportError:  # Windows has no resource module
    resource = None


def max_rss_kb():
    """Peak resident set size of this process (kilobytes on Linux); 0 where
    the ``resource`` module does not exist"""
    if resource is None:
        return 0
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def mp_context():
    "``fork`` when available (the children share the loaded modules)"
    methods = multiprocessing.get_all_start_methods()
    return multiprocessing.get_context("fork" if "fork" in methods else None)


# -- the EvoDAG unit -------------------------------------------------------

def member_paths(directory, i):
    """Files of member ``i``: predictions, JSON, error and (optional)
    model"""
    directory = Path(directory)
    return {"npz": directory / ("member-%d.npz" % i),
            "json": directory / ("member-%d.json" % i),
            "error": directory / ("member-%d.error.txt" % i),
            "model": directory / ("member-%d.model.gz" % i)}


def fit_member(task):
    """Fit one member and write its files; the argument is a tuple
    ``(base, dataset, config, repeat, fold, quick, i, keep_models)``.
    Returns ``(i, error or None)``.

    The member is ``EvoDAGRegressor(random_state=i, params=params_for(...))``
    fitted on the training rows of the fold (no test set is given to
    ``fit``); it then predicts the test and the training rows."""
    base, dataset, config, repeat, fold, quick, i, keep_models = task
    directory = unit_dir(base, dataset, config, repeat, fold, quick)
    paths = member_paths(directory, i)
    try:
        from EvoDAG.estimators import EvoDAGRegressor
        X_train, X_test, y_train, _ = load_fold(base, dataset, repeat, fold)
        params = configs.params_for(config, quick)
        t0 = time.perf_counter()
        member = EvoDAGRegressor(random_state=i, params=params).fit(
            X_train, y_train)
        seconds = time.perf_counter() - t0
        hy_test = np.asarray(member.predict(X_test), dtype=np.float64)
        hy_train = np.asarray(member.predict(X_train), dtype=np.float64)
        write_npz(paths["npz"], hy_test=hy_test, hy_train=hy_train)
        if keep_models:
            write_atomic(paths["model"], gzip.compress(pickle.dumps(member)))
        model = member.model_
        info = {"seed": i, "fit_seconds": seconds,
                "host": socket.gethostname(),
                "size": int(model.size), "height": int(model.height),
                "max_rss_kb": max_rss_kb()}
        try:
            info["fitness_vs"] = float(model.fitness_vs)
        except Exception:
            pass
        if paths["error"].exists():
            paths["error"].unlink()
        write_json(paths["json"], info)  # last: it says the member is done
        return i, None
    except Exception:
        text = traceback.format_exc()
        write_atomic(paths["error"], text.encode("utf8"))
        return i, text


def done_members(directory, members):
    "Members that have their JSON file"
    return [i for i in range(members)
            if member_paths(directory, i)["json"].exists()]


def run_members(tasks, directory, workers, label, log=print):
    """Fit the members of ``tasks`` (``fit_member`` arguments), at most
    ``workers`` processes at a time, and return the sorted indices of those
    that have no JSON file afterwards.

    One fresh process per member. They are not a ``multiprocessing.Pool``
    because a Pool never returns when a worker is killed by a signal (the
    out-of-memory killer): here a process that ends without its JSON file
    is a failed member."""
    ctx = mp_context()
    pending = list(tasks)
    running = {}
    failed = []
    workers = max(1, min(workers, len(pending)))
    try:
        while pending or running:
            while pending and len(running) < workers:
                task = pending.pop(0)
                i = task[6]
                error_path = member_paths(directory, i)["error"]
                if error_path.exists():  # the error of an earlier attempt
                    error_path.unlink()
                proc = ctx.Process(target=fit_member, args=(task,))
                proc.start()
                running[i] = proc
            for i, proc in list(running.items()):
                proc.join(timeout=0.2)
                if proc.is_alive():
                    continue
                del running[i]
                paths = member_paths(directory, i)
                if proc.exitcode != 0 and not paths["json"].exists():
                    if not paths["error"].exists():
                        write_atomic(paths["error"], (
                            "process died with exit code %s\n"
                            % proc.exitcode).encode("utf8"))
                if paths["json"].exists():
                    log("%s: member %d done" % (label, i))
                else:
                    failed.append(i)
                    text = (paths["error"].read_text()
                            if paths["error"].exists() else "no result file")
                    log("%s: member %d FAILED\n%s" % (label, i, text))
    finally:
        for proc in running.values():  # an interruption of this process
            proc.terminate()
            proc.join()
    return sorted(failed)


def result_has_members(path, members):
    """Whether ``path`` is the ``result.json`` of an ensemble of ``members``
    members (a missing or unreadable file is not)."""
    try:
        with open(path) as fpt:
            result = json.load(fpt)
        return (result.get("members") == members
                and result.get("interface") == INTERFACE)
    except (OSError, ValueError, AttributeError):
        return False


def build_result(base, dataset, config, repeat, fold, quick, members):
    """Combine the member predictions, write ``predictions.npz`` and return
    the content of ``result.json``."""
    directory = unit_dir(base, dataset, config, repeat, fold, quick)
    X_train, X_test, y_train, y_test = load_fold(base, dataset, repeat, fold)
    predictions, infos = [], []
    for i in range(members):
        paths = member_paths(directory, i)
        with np.load(paths["npz"]) as stored:
            predictions.append(stored["hy_test"])
        with open(paths["json"]) as fpt:
            infos.append(json.load(fpt))
    predictions = np.asarray(predictions, dtype=np.float64)
    hy = ensemble_prediction(predictions)
    finite = np.isfinite(predictions).all(axis=1)
    member_rmse = [rmse(y_test, p) for p in predictions[finite]]
    fit_seconds = float(sum(x["fit_seconds"] for x in infos))
    # before result.json: the unit is finished when result.json exists
    write_npz(directory / "predictions.npz", y_test=y_test, hy=hy)
    return {
        "dataset": dataset, "config": config, "repeat": int(repeat),
        "fold": int(fold), "quick": bool(quick), "interface": INTERFACE,
        "members": members,
        "rmse": rmse(y_test, hy), "mae": mae(y_test, hy), "r2": r2(y_test, hy),
        "members_rmse_mean": (float(np.mean(member_rmse)) if member_rmse
                              else None),
        "members_not_finite": int(members - finite.sum()),
        "fit_seconds": fit_seconds,
        "fit_seconds_per_sample": fit_seconds / len(y_train),
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "n_variables": int(X_train.shape[1]),
        "max_rss_kb": max(x["max_rss_kb"] for x in infos),
        "params": configs.params_for(config, quick),
        "environment": environment(sklearn=True),
    }


def run_evodag_unit(base, dataset, config, repeat, fold, workers=1,
                    members=None, quick=False, keep_models=False, log=print):
    """Run the missing members of a unit and, when all are done, write
    ``result.json``. Returns the exit status (1 if a member failed)."""
    base = Path(base)
    members = configs.n_members(quick) if members is None else members
    directory = unit_dir(base, dataset, config, repeat, fold, quick)
    label = "%s %s %s" % (dataset, config, fold_name(repeat, fold))
    if result_has_members(directory / "result.json", members):
        log("%s: already done" % label)
        return 0
    load_fold(base, dataset, repeat, fold)  # fail early on a bad dataset
    directory.mkdir(parents=True, exist_ok=True)
    done = set(done_members(directory, members))
    pending = [i for i in range(members) if i not in done]
    failed = []
    if pending:
        tasks = [(str(base), dataset, config, repeat, fold, quick, i,
                  keep_models) for i in pending]
        failed = run_members(tasks, directory, workers, label, log)
    if failed:
        log("%s: members %s failed" % (label, failed))
        return 1
    result = build_result(base, dataset, config, repeat, fold, quick,
                          members)
    write_json(directory / "result.json", result)
    log("%s: RMSE %.6g, R2 %.4f, %.1f s of training"
        % (label, result["rmse"], result["r2"], result["fit_seconds"]))
    return 0


# -- the scikit-learn unit -------------------------------------------------

def make_regressor(name):
    """A new ``Pipeline(StandardScaler(), regressor)`` with default
    parameters (and ``random_state=0`` when the regressor has one), or
    ``None`` if the installed scikit-learn lacks the regressor."""
    for label, module, cls in SKLEARN:
        if label == name:
            kwargs = {}
            try:
                from sklearn.pipeline import make_pipeline
                from sklearn.preprocessing import StandardScaler
                klass = getattr(importlib.import_module(module), cls)
            except (ImportError, AttributeError):
                if name not in configs.FALLBACK:
                    return None
                module, cls, kwargs = configs.FALLBACK[name]
                try:
                    klass = getattr(importlib.import_module(module), cls)
                except (ImportError, AttributeError):
                    return None
            with quiet_deprecation():
                estimator = klass(**kwargs)
            if "random_state" in estimator.get_params():
                estimator.set_params(random_state=0)
            return make_pipeline(StandardScaler(), estimator)
    raise ValueError("unknown regressor %r" % name)


@contextlib.contextmanager
def quiet_deprecation():
    """A context that hides the ``FutureWarning`` of a deprecated class
    (``PassiveAggressiveRegressor`` in scikit-learn 1.8 and 1.9)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning,
                                message=r"Class \w+ is deprecated")
        yield


def regressor_class(estimator):
    "The class name of the regressor of a pipeline of ``make_regressor``"
    return type(estimator.steps[-1][1]).__name__


def available_regressors(names=None):
    "The regressors of ``names`` (all by default) that scikit-learn has"
    names = configs.SKLEARN_NAMES if names is None else names
    return [n for n in names if make_regressor(n) is not None]


def _fit_regressor(name, base, dataset, repeat, fold, conn):
    "Child process: fit, measure and send a dictionary through ``conn``"
    try:
        X_train, X_test, y_train, y_test = load_fold(base, dataset, repeat,
                                                     fold)
        estimator = make_regressor(name)
        t0 = time.perf_counter()
        with quiet_deprecation():
            estimator.fit(X_train, y_train)
        t1 = time.perf_counter()
        hy = np.asarray(estimator.predict(X_test), dtype=np.float64)
        t2 = time.perf_counter()
        result = {"class": regressor_class(estimator),
                  "params": {k: repr(v) for k, v in
                             estimator.steps[-1][1].get_params().items()},
                  "rmse": rmse(y_test, hy), "mae": mae(y_test, hy),
                  "r2": r2(y_test, hy), "fit_seconds": t1 - t0,
                  "fit_seconds_per_sample": (t1 - t0) / len(y_train),
                  "predict_seconds": t2 - t1,
                  "n_train": int(len(y_train)), "n_test": int(len(y_test)),
                  "max_rss_kb": max_rss_kb(),
                  # the parent stores them in the .npz, not in the JSON
                  "hy": hy.tolist()}
    except BaseException as error:
        result = {"error": "%s: %s" % (type(error).__name__, error)}
    conn.send(result)
    conn.close()


def run_regressor(name, base, dataset, repeat, fold, timeout_seconds):
    "Fit one regressor on a fold in a child process; errors are results"
    ctx = mp_context()
    parent, child = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_fit_regressor,
                          args=(name, str(base), dataset, repeat, fold,
                                child))
    process.start()
    child.close()
    if parent.poll(timeout_seconds):
        try:
            result = parent.recv()
        except EOFError:
            result = {"error": "the process died (exit code %s)"
                      % process.exitcode}
        process.join()
        return result
    process.terminate()
    process.join()
    return {"error": "timeout"}


def sklearn_result_path(base, dataset, name, repeat, fold, quick=False):
    "The JSON of a regressor on a fold"
    return (sklearn_dir(base, dataset, name, quick)
            / (fold_name(repeat, fold) + ".json"))


def pending_folds(base, dataset, name, folds, quick=False):
    "The ``(repeat, fold)`` pairs of ``folds`` without a result of ``name``"
    return [(r, f) for r, f in folds
            if not sklearn_result_path(base, dataset, name, r, f,
                                       quick).exists()]


def select_folds(folds, repeats=None, repeat=None, fold=None):
    """The pairs of ``folds`` in the first ``repeats`` repeats (all when
    ``None``), restricted to ``repeat`` and ``fold`` when they are given."""
    return [(r, f) for r, f in folds
            if (repeats is None or r < repeats)
            and (repeat is None or r == repeat)
            and (fold is None or f == fold)]


def run_sklearn_unit(base, dataset, quick=False,
                     timeout_hours=DEFAULT_SKLEARN_TIMEOUT_HOURS, names=None,
                     log=print, repeats=None, repeat=None, fold=None):
    """Fit the regressors (all by default, or ``names``) on every fold of the
    dataset without a result (or on those that :func:`select_folds` keeps);
    returns the exit status 0. A regressor that the installed scikit-learn
    lacks is skipped."""
    import sklearn
    data = load_data(base, dataset)
    folds = select_folds(folds_of(data), repeats, repeat, fold)
    for name in names or configs.SKLEARN_NAMES:
        if make_regressor(name) is None:
            log("%s %s: not in scikit-learn %s, skipped"
                % (dataset, name, sklearn.__version__))
            continue
        directory = sklearn_dir(base, dataset, name, quick)
        directory.mkdir(parents=True, exist_ok=True)
        for r, f in pending_folds(base, dataset, name, folds, quick):
            path = sklearn_result_path(base, dataset, name, r, f, quick)
            result = run_regressor(name, base, dataset, r, f,
                                   timeout_hours * 3600.0)
            hy = result.pop("hy", None)
            if hy is not None:
                y_test = datasets.split(data, r, f)[3]
                write_npz(path.with_suffix(".npz"), y_test=y_test,
                          hy=np.asarray(hy, dtype=np.float64))
            record = {"dataset": dataset, "regressor": name,
                      "repeat": int(r), "fold": int(f),
                      "quick": bool(quick), **result,
                      "environment": environment(sklearn=True)}
            write_json(path, record)
            log("%s %s %s: %s" % (
                dataset, name, fold_name(r, f),
                "error: " + result["error"] if "error" in result
                else "RMSE %.6g" % result["rmse"]))
    return 0


# -- command line ----------------------------------------------------------

def main(argv=None):
    "Command line; returns the exit status"
    parser = argparse.ArgumentParser(
        description="Run one unit of the regression experiments.")
    parser.add_argument("--dataset", required=True,
                        help="name of a prepared dataset")
    parser.add_argument("--config", help="a configuration of configs.py")
    parser.add_argument("--repeat", type=int,
                        help="repeat of the OpenML task (with --sklearn, "
                             "only this repeat)")
    parser.add_argument("--fold", type=int,
                        help="fold of the repeat (with --sklearn, only this "
                             "fold)")
    parser.add_argument("--repeats", type=int, metavar="N",
                        help="with --sklearn, only the first N repeats")
    parser.add_argument("--sklearn", action="store_true",
                        help="run the scikit-learn regressors instead, on "
                             "every repeat and fold")
    parser.add_argument("--regressors", nargs="+", metavar="NAME",
                        help="with --sklearn, only these regressors "
                             "(default: all)")
    parser.add_argument("--regressor-index", type=int, metavar="N",
                        help="with --sklearn, only the N-th regressor of "
                             "configs.SKLEARN, for a job array")
    parser.add_argument("--task-file", help="JSON list of [config, repeat, "
                        "fold] written by submit.py")
    parser.add_argument("--task-index", type=int,
                        help="position in --task-file (default: "
                             "$SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--workers", type=int, default=1,
                        help="members trained at the same time")
    parser.add_argument("--members", type=int,
                        help="members of the ensemble (default 30, 3 with "
                             "--quick)")
    parser.add_argument("--quick", action="store_true",
                        help="tiny parameters and 3 members, to test")
    parser.add_argument("--keep-models", action="store_true",
                        help="also store each fitted member (a gzip pickle)")
    parser.add_argument("--sklearn-timeout", type=float,
                        default=DEFAULT_SKLEARN_TIMEOUT_HOURS,
                        metavar="HOURS",
                        help="hours allowed to each scikit-learn fit")
    parser.add_argument("--root", help="experiments directory (default: "
                        "$%s or <repository>/experiments); the files are in "
                        "its regression subdirectory" % ENV_ROOT)
    args = parser.parse_args(argv)
    base = resolve_base(args.root)
    if args.sklearn:
        names = args.regressors
        unknown = [n for n in names or [] if n not in configs.SKLEARN_NAMES]
        if unknown:
            parser.error("unknown regressors: %s; choose among %s"
                         % (", ".join(unknown),
                            ", ".join(configs.SKLEARN_NAMES)))
        if args.regressor_index is not None:
            if not 0 <= args.regressor_index < len(configs.SKLEARN_NAMES):
                parser.error("--regressor-index must be between 0 and %d"
                             % (len(configs.SKLEARN_NAMES) - 1))
            names = [configs.SKLEARN_NAMES[args.regressor_index]]
        return run_sklearn_unit(base, args.dataset, args.quick,
                                args.sklearn_timeout, names,
                                repeats=args.repeats, repeat=args.repeat,
                                fold=args.fold)
    config, repeat, fold = args.config, args.repeat, args.fold
    if args.task_file:
        index = args.task_index
        if index is None:
            index = int(os.environ["SLURM_ARRAY_TASK_ID"])
        with open(args.task_file) as fpt:
            config, repeat, fold = json.load(fpt)[index]
    if config is None or repeat is None or fold is None:
        parser.error("give --config, --repeat and --fold, or --task-file, "
                     "or --sklearn")
    if config not in configs.ALL_CONFIGS:
        parser.error("unknown configuration %r; choose among %s"
                     % (config, ", ".join(sorted(configs.ALL_CONFIGS))))
    return run_evodag_unit(base, args.dataset, config, int(repeat),
                           int(fold), args.workers, args.members, args.quick,
                           args.keep_models)


if __name__ == "__main__":
    sys.exit(main())
