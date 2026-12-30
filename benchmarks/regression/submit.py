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
"""Submit the regression experiments to Slurm.

    python benchmarks/regression/submit.py --dry-run
    python benchmarks/regression/submit.py --dry-run --smoke
    python benchmarks/regression/submit.py --datasets abalone kin8nm --configs default rnd-rnd
    python benchmarks/regression/submit.py --repeats 1
    python benchmarks/regression/submit.py
    python benchmarks/regression/submit.py --status
    python benchmarks/regression/submit.py --wait 600

The prepared datasets and their manifest come from ``datasets.py``. For each
dataset, the pending EvoDAG units (configuration × repeat × fold without a
complete ``result.json``; a unit of ``run.py``) go into task files
``logs/<dataset>.<stamp>-<k>.tasks.json`` (one ``[config, repeat, fold]`` per
task) and are submitted as job arrays of at most ``--max-array`` tasks, one
array per file. A one-core job array per dataset has one task per
scikit-learn regressor with folds that have no result. The cores and the
memory of an EvoDAG array follow the size of the dataset (:func:`member_mb`,
:func:`resources`). What is done is never submitted again and an unfinished
unit resumes at the member level, so submitting again is always safe. A
dataset that still has jobs of this campaign in the queue (job names
``reg-<dataset>`` and ``reg-<dataset>-sklearn``) is skipped, and if ``squeue``
fails nothing is submitted. Datasets are submitted heaviest first (by
``n_examples``).

``--dry-run`` writes nothing (no directory, no task file) and submits
nothing: it prints every ``sbatch`` command, its tasks and its resources.
``--smoke`` is the five smallest datasets of the manifest in quick mode,
repeat 0 and fold 0 only, every configuration and every regressor.
``--status`` prints what is finished, partial and missing per dataset and
configuration; ``--wait SECONDS`` waits until the queue holds no job of the
campaign and prints the progress.
"""
import argparse
import getpass
import importlib.util
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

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

POPSIZE = 4000
QUICK_POPSIZE = configs.QUICK["popsize"]
# peak memory of a member over ``8 * popsize * n_train`` bytes (one output in
# regression): the factor and the base of benchmarks/ecj2022/submit.py
MEMORY_FACTOR = 1.8
BASE_MB = 1500
SKLEARN_MB = 16000
JOB_PREFIX = "reg-"
MAX_ARRAY = 1000
N_SMOKE = 5


# -- resources -------------------------------------------------------------

def member_mb(n_train, popsize=POPSIZE):
    """Memory in megabytes requested for one member: ``MEMORY_FACTOR`` times
    the outputs of the population (``8 * popsize * n_train`` bytes) plus
    ``BASE_MB``."""
    return int(math.ceil(MEMORY_FACTOR * 8 * popsize * n_train / 1e6)) \
        + BASE_MB


def resources(n_train, quick=False, max_workers=8, max_mem_mb=120000):
    """``(workers, mem_mb)`` of an array: as many members at the same time
    as ``max_workers``, ``max_mem_mb`` and the members of a unit allow (at
    least one), and the memory of all of them."""
    one = member_mb(n_train, QUICK_POPSIZE if quick else POPSIZE)
    workers = max(1, min(max_workers, configs.n_members(quick),
                         max_mem_mb // one))
    return workers, workers * one


# -- manifest and state of the results -------------------------------------

def read_manifest(base):
    "Entries of ``data/manifest.json`` by name; a clear error if it is missing"
    path = Path(base) / "data" / "manifest.json"
    if not path.exists():
        raise SystemExit("%s does not exist: prepare the data with "
                         "benchmarks/regression/datasets.py" % path)
    with open(path) as fpt:
        return {entry["name"]: entry for entry in json.load(fpt)}


def select_datasets(manifest, names):
    "The requested datasets (all by default), each of them prepared"
    names = list(names) if names else list(manifest)
    bad = [n for n in names if n not in manifest or "error" in manifest[n]]
    if bad:
        raise SystemExit("not prepared: %s; run "
                         "benchmarks/regression/datasets.py first"
                         % ", ".join(bad))
    return names


def smoke_datasets(manifest):
    "The ``N_SMOKE`` datasets with the fewest examples, smallest first"
    return sorted(manifest, key=lambda d: manifest[d]["n_examples"])[:N_SMOKE]


def heaviest_first(manifest, datasets):
    "The datasets in decreasing order of ``n_examples``, ties in order"
    return sorted(datasets, key=lambda d: -manifest[d]["n_examples"])


def dataset_folds(base, dataset, repeats=None, first_fold=False):
    """``(folds, n_train)`` of a dataset: its ``(repeat, fold)`` pairs (the
    first ``repeats`` repeats, or only repeat 0 and fold 0 with
    ``first_fold``) and the largest training part among all its folds."""
    with np.load(runner.data_path(base, dataset)) as data:
        test_fold = np.asarray(data["test_fold"])
    folds = runner.folds_of({"test_fold": test_fold})
    n_train = max(int(np.sum(test_fold[r] != f)) for r, f in folds)
    if first_fold:
        folds = runner.select_folds(folds, repeat=0, fold=0)
    else:
        folds = runner.select_folds(folds, repeats)
    return folds, n_train


def unit_done(base, dataset, config, repeat, fold, quick=False):
    """Whether the ``result.json`` of a unit exists with the expected number
    of members"""
    return runner.result_has_members(
        runner.unit_dir(base, dataset, config, repeat, fold, quick)
        / "result.json", configs.n_members(quick))


def pending_tasks(base, dataset, config_names, folds, quick=False):
    "The ``[config, repeat, fold]`` without a finished unit"
    return [[c, r, f] for c in config_names for r, f in folds
            if not unit_done(base, dataset, c, r, f, quick)]


def pending_regressors(base, dataset, folds, quick=False, names=None):
    """Positions, in ``configs.SKLEARN_NAMES``, of the regressors that the
    installed scikit-learn has and that miss a result on some fold"""
    names = runner.available_regressors() if names is None else names
    return [i for i, n in enumerate(configs.SKLEARN_NAMES)
            if n in names and runner.pending_folds(base, dataset, n, folds,
                                                   quick)]


def array_spec(indices):
    "The ``--array`` list of sorted indices, with ranges: ``0-2,5,7-8``"
    parts, i = [], 0
    indices = sorted(indices)
    while i < len(indices):
        j = i
        while j + 1 < len(indices) and indices[j + 1] == indices[j] + 1:
            j += 1
        parts.append(str(indices[i]) if i == j
                     else "%d-%d" % (indices[i], indices[j]))
        i = j + 1
    return ",".join(parts)


# -- the jobs --------------------------------------------------------------

def running_jobs(retries=2, pause=5):
    """Names of the jobs of this campaign in the queue. ``[]`` only when
    ``squeue`` is not installed; when it fails it is tried again ``retries``
    times, ``pause`` seconds apart, and then the program stops: with the
    queue unknown, a dataset that is running could be submitted twice."""
    if shutil.which("squeue") is None:
        return []
    problem = ""
    for attempt in range(retries + 1):
        if attempt:
            time.sleep(pause)
        try:
            done = subprocess.run(
                ["squeue", "-u", os.environ.get("USER") or getpass.getuser(),
                 "-h", "-o", "%j %T"], stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, timeout=60)
        except (OSError, subprocess.SubprocessError) as error:
            problem = "%s: %s" % (type(error).__name__, error)
            continue
        if done.returncode != 0:
            problem = "exit status %s: %s" % (
                done.returncode, done.stderr.decode().strip())
            continue
        jobs = []
        for line in done.stdout.decode().splitlines():
            parts = line.split()
            if parts and parts[0].startswith(JOB_PREFIX):
                jobs.append(parts[0])
        return jobs
    raise SystemExit("squeue failed: %s; nothing was submitted" % problem)


def job_name(dataset, sklearn=False):
    "Name of the jobs of a dataset"
    return "%s%s%s" % (JOB_PREFIX, dataset, "-sklearn" if sklearn else "")


def timestamp():
    "One timestamp per call of the program, in the names of the task files"
    return time.strftime("%Y%m%d-%H%M%S")


def plan(base, manifest, datasets, config_names, quick=False, max_workers=8,
         max_mem_mb=120000, max_parallel=None, with_sklearn=True, busy=(),
         stamp=None, sklearn_timeout=None, repeats=None, first_fold=False,
         max_array=MAX_ARRAY, regressors=None):
    """The jobs to submit: a list of dictionaries with the ``sbatch``
    argument list (``argv``), the tasks and the resources. Datasets whose
    jobs are in ``busy`` are left out. ``regressors`` are the names that
    the installed scikit-learn has (found when ``None``)."""
    base = Path(base)
    run_py = str(HERE / "run.py")
    stamp = stamp or timestamp()
    logs = base / "logs"
    output = "--output=%s" % (logs / "%x-%A_%a.out")
    jobs = []
    for dataset in datasets:
        folds, n_train = dataset_folds(base, dataset, repeats, first_fold)
        common = [sys.executable, run_py, "--dataset", dataset,
                  "--root", str(base.parent)]
        if quick:
            common.append("--quick")
        tasks = pending_tasks(base, dataset, config_names, folds, quick)
        if tasks and job_name(dataset) not in busy:
            workers, mem = resources(n_train, quick, max_workers, max_mem_mb)
            for k, start in enumerate(range(0, len(tasks), max_array)):
                chunk = tasks[start:start + max_array]
                task_file = logs / ("%s.%s-%d.tasks.json"
                                    % (dataset, stamp, k))
                array = "0-%d" % (len(chunk) - 1)
                if max_parallel:
                    array += "%%%d" % max_parallel
                wrap = common + ["--task-file", str(task_file),
                                 "--workers", str(workers)]
                jobs.append({
                    "dataset": dataset, "kind": "evodag", "tasks": chunk,
                    "task_file": task_file, "workers": workers,
                    "cpus": workers, "mem_mb": mem, "n_train": n_train,
                    "argv": ["sbatch", "--parsable",
                             "--job-name=" + job_name(dataset),
                             "--array=" + array,
                             "--cpus-per-task=%d" % workers,
                             "--mem=%dM" % mem, output,
                             "--wrap", shlex.join(wrap)]})
        if not with_sklearn or job_name(dataset, True) in busy:
            continue
        if regressors is None:
            regressors = runner.available_regressors()
        pending = pending_regressors(base, dataset, folds, quick, regressors)
        if not pending:
            continue
        wrap = common + ["--sklearn"]
        if first_fold:
            wrap += ["--repeat", "0", "--fold", "0"]
        elif repeats is not None:
            wrap += ["--repeats", str(repeats)]
        if sklearn_timeout is not None:
            wrap += ["--sklearn-timeout", "%g" % sklearn_timeout]
        # one task per regressor: the task id is its position in the table
        wrap = shlex.join(wrap) + " --regressor-index $SLURM_ARRAY_TASK_ID"
        array = array_spec(pending)
        if max_parallel:
            array += "%%%d" % max_parallel
        jobs.append({
            "dataset": dataset, "kind": "sklearn",
            "tasks": [configs.SKLEARN_NAMES[i] for i in pending],
            "task_file": None, "workers": 1, "cpus": 1,
            "mem_mb": SKLEARN_MB, "n_train": n_train,
            "argv": ["sbatch", "--parsable",
                     "--job-name=" + job_name(dataset, True),
                     "--array=" + array, "--cpus-per-task=1",
                     "--mem=%dM" % SKLEARN_MB, output, "--wrap", wrap]})
    return jobs


def describe_tasks(tasks):
    "The tasks of a job as text: ``config:r<r>-f<f>`` or regressor names"
    return " ".join(t if isinstance(t, str)
                    else "%s:%s" % (t[0], runner.fold_name(t[1], t[2]))
                    for t in tasks)


def submit(jobs, base, dry_run=False, log=print):
    """Write the task files and submit the jobs; every submission is appended
    to ``logs/submissions.jsonl``. With ``dry_run`` nothing is written and
    nothing is submitted: the commands are printed, each followed by its
    tasks and resources."""
    base = Path(base)
    logs = base / "logs"
    for job in jobs:
        if not dry_run:
            logs.mkdir(parents=True, exist_ok=True)
            if job["task_file"] is not None:
                runner.write_json(job["task_file"], job["tasks"])
        log(shlex.join(job["argv"]))
        if dry_run:
            log("#   %s %s array of %d tasks, %d cpus, %d MB (largest "
                "training part %d)%s: %s" % (
                    job["dataset"], job["kind"], len(job["tasks"]),
                    job["cpus"], job["mem_mb"], job["n_train"],
                    "" if job["task_file"] is None else
                    " (task file %s)" % job["task_file"],
                    describe_tasks(job["tasks"])))
            continue
        done = subprocess.run(job["argv"], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE)
        if done.returncode != 0:
            raise SystemExit("sbatch failed for %s: %s"
                             % (job["dataset"], done.stderr.decode().strip()))
        job["job_id"] = done.stdout.decode().strip().split(";")[0]
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "job_id": job["job_id"], "dataset": job["dataset"],
                  "kind": job["kind"], "tasks": job["tasks"],
                  "cpus": job["cpus"], "mem_mb": job["mem_mb"]}
        if job["task_file"] is not None:
            record["task_file"] = str(job["task_file"])
        with open(logs / "submissions.jsonl", "a") as fpt:
            fpt.write(json.dumps(record) + "\n")
        log("submitted job %s (%s, %d tasks)" % (
            job["job_id"], job_name(job["dataset"], job["kind"] == "sklearn"),
            len(job["tasks"])))


# -- status ----------------------------------------------------------------

def unit_state(base, dataset, config, repeat, fold, members, quick=False):
    "``(finished, members_done, n_errors)`` of one EvoDAG unit"
    directory = runner.unit_dir(base, dataset, config, repeat, fold, quick)
    if runner.result_has_members(directory / "result.json", members):
        return True, members, 0
    if not directory.exists():
        return False, 0, 0
    done = len(runner.done_members(directory, members))
    errors = len(list(directory.glob("member-*.error.txt")))
    return False, done, errors


def status(base, datasets, config_names, quick=False, log=print, queue=None,
           repeats=None, first_fold=False):
    """Print, per dataset and configuration, the units finished, partial
    (some members done), failed (a member with an error) and missing, and
    the folds of the regressors; returns the totals."""
    members = configs.n_members(quick)
    queue = running_jobs() if queue is None else queue
    totals = {"units": 0, "finished": 0, "partial": 0, "failed": 0,
              "missing": 0, "sklearn_folds": 0, "sklearn_done": 0}
    for dataset in datasets:
        folds, _ = dataset_folds(base, dataset, repeats, first_fold)
        jobs = sorted(set(j for j in queue
                          if j in (job_name(dataset),
                                   job_name(dataset, True))))
        log("%s (%d folds)%s" % (dataset, len(folds),
                                 "; in the queue: " + ", ".join(jobs)
                                 if jobs else ""))
        for config in config_names:
            counts = {"finished": 0, "partial": 0, "failed": 0, "missing": 0}
            for r, f in folds:
                ok, done, errors = unit_state(base, dataset, config, r, f,
                                              members, quick)
                key = ("finished" if ok else "failed" if errors
                       else "partial" if done else "missing")
                counts[key] += 1
            log("    %-14s %4d/%d finished, %d partial, %d failed, "
                "%d missing" % (config, counts["finished"], len(folds),
                                counts["partial"], counts["failed"],
                                counts["missing"]))
            totals["units"] += len(folds)
            for key, value in counts.items():
                totals[key] += value
        n_done = sum(len(folds) - len(runner.pending_folds(
            base, dataset, n, folds, quick)) for n in configs.SKLEARN_NAMES)
        n_all = len(folds) * len(configs.SKLEARN_NAMES)
        log("    %-14s %4d/%d regressor folds" % ("sklearn", n_done, n_all))
        totals["sklearn_folds"] += n_all
        totals["sklearn_done"] += n_done
    log("total: %(finished)d/%(units)d units finished, %(partial)d partial, "
        "%(failed)d failed, %(missing)d missing; %(sklearn_done)d/"
        "%(sklearn_folds)d regressor folds; %(jobs)d jobs of the campaign in "
        "the queue" % dict(totals, jobs=len(queue)))
    return totals


def wait(base, datasets, config_names, quick, seconds, log=print,
         repeats=None, first_fold=False):
    """Wait until the queue has no job of the campaign or ``seconds`` have
    passed (checking once a minute) and print one line with the progress.
    Nothing is submitted; a failure of ``squeue`` is not fatal."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            queue = running_jobs(retries=0)
        except SystemExit:
            queue = None
        remaining = deadline - time.monotonic()
        if queue == [] or remaining <= 0:
            break
        time.sleep(min(60, max(remaining, 0)))
    totals = status(base, datasets, config_names, quick,
                    log=lambda *a: None, queue=queue or [], repeats=repeats,
                    first_fold=first_fold)
    log("queue: %s jobs left; units finished %d/%d, failed %d; regressor "
        "folds %d/%d" % ("unknown" if queue is None else len(queue),
                         totals["finished"], totals["units"],
                         totals["failed"], totals["sklearn_done"],
                         totals["sklearn_folds"]))
    return 0


# -- command line ----------------------------------------------------------

def main(argv=None):
    "Command line; returns the exit status"
    parser = argparse.ArgumentParser(
        description="Submit the regression experiments to Slurm.")
    parser.add_argument("--datasets", nargs="+", metavar="NAME",
                        help="only these datasets (default: all prepared)")
    parser.add_argument("--configs", nargs="+", metavar="NAME",
                        help="only these configurations (default: the %d of "
                             "configs.py)" % len(configs.CONFIGS))
    parser.add_argument("--repeats", type=int, metavar="N",
                        help="only the first N repeats of each task")
    parser.add_argument("--smoke", action="store_true",
                        help="the %d smallest datasets, --quick, repeat 0 "
                             "and fold 0 only" % N_SMOKE)
    parser.add_argument("--quick", action="store_true",
                        help="tiny parameters and 3 members (see run.py)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the sbatch commands, their tasks and "
                             "resources; it submits and writes nothing")
    parser.add_argument("--status", action="store_true",
                        help="print what is finished, partial and missing")
    parser.add_argument("--wait", type=float, metavar="SECONDS",
                        help="submit nothing: wait until no job of the "
                             "campaign is in the queue or SECONDS have "
                             "passed, then print one line of progress")
    parser.add_argument("--sklearn-timeout", type=float, default=None,
                        metavar="HOURS",
                        help="hours allowed to each scikit-learn fit "
                             "(default %g, that of run.py)"
                             % runner.DEFAULT_SKLEARN_TIMEOUT_HOURS)
    parser.add_argument("--no-sklearn", action="store_true",
                        help="do not submit the scikit-learn jobs")
    parser.add_argument("--max-workers", type=int, default=8,
                        help="members trained at the same time in a task")
    parser.add_argument("--max-mem-mb", type=int, default=120000,
                        help="memory of a task in megabytes")
    parser.add_argument("--max-parallel", type=int, default=None,
                        help="tasks of an array that run at the same time")
    parser.add_argument("--max-array", type=int, default=MAX_ARRAY,
                        help="tasks of an array (default %d; the cluster's "
                             "MaxArraySize is 1001)" % MAX_ARRAY)
    parser.add_argument("--root", help="experiments directory (default: "
                        "$%s or <repository>/experiments); the files are in "
                        "its regression subdirectory" % runner.ENV_ROOT)
    args = parser.parse_args(argv)
    if args.max_array < 1:
        parser.error("--max-array must be at least 1")
    base = runner.resolve_base(args.root)
    config_names = args.configs or list(configs.CONFIGS)
    # the names of POWMUL_CONFIGS are accepted, but only when given
    unknown = [c for c in config_names if c not in configs.ALL_CONFIGS]
    if unknown:
        parser.error("unknown configurations: %s" % ", ".join(unknown))
    manifest = read_manifest(base)
    quick = args.quick or args.smoke
    names = args.datasets or (smoke_datasets(manifest) if args.smoke
                              else None)
    datasets = select_datasets(manifest, names)
    selection = dict(repeats=args.repeats, first_fold=args.smoke)
    if args.status:
        status(base, datasets, config_names, quick, **selection)
        return 0
    if args.wait is not None:
        return wait(base, datasets, config_names, quick, args.wait,
                    **selection)
    if not args.dry_run and shutil.which("sbatch") is None:
        raise SystemExit("sbatch is not on the PATH: this needs a Slurm "
                         "login node (use --dry-run to see the commands)")
    jobs = plan(base, manifest, heaviest_first(manifest, datasets),
                config_names, quick, args.max_workers, args.max_mem_mb,
                args.max_parallel, not args.no_sklearn,
                busy=set(running_jobs()), sklearn_timeout=args.sklearn_timeout,
                max_array=args.max_array, **selection)
    if not jobs:
        print("nothing to submit")
        return 0
    submit(jobs, base, args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
