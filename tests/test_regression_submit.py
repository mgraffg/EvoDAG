"""Tests of ``benchmarks/regression/submit.py``. No network and no Slurm:
``sbatch`` and ``squeue`` are monkeypatched or shell stand-ins, and
everything is written in ``tmp_path`` on tiny synthetic datasets."""
import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "benchmarks" / "regression"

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


submit = load("regression_submit", "submit.py")
runner = submit.runner
configs = submit.configs

N_CONFIGS = len(configs.CONFIGS)
# a regressor list that does not depend on the installed scikit-learn
REGRESSORS = list(configs.SKLEARN_NAMES)


def make_dataset(base, name, n, n_repeats=1, n_folds=2, seed=0):
    "A prepared dataset and its manifest entry in ``base``"
    rng = np.random.RandomState(seed)
    X = rng.randn(n, 2)
    y = X[:, 0] + rng.randn(n)
    test_fold = np.array([rng.permutation(np.arange(n) % n_folds)
                          for _ in range(n_repeats)], dtype=np.int16)
    data = Path(base) / "data"
    data.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data / (name + ".npz"), X=X, y=y, test_fold=test_fold)
    path = data / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else []
    manifest.append({"name": name, "n_examples": n, "n_variables": 2,
                     "n_repeats": n_repeats, "n_folds": n_folds})
    path.write_text(json.dumps(manifest))


def make_base(tmp_path, sizes=(("alpha", 40), ("beta", 60)), n_repeats=1,
              n_folds=2):
    base = runner.resolve_base(str(tmp_path))
    for i, (name, n) in enumerate(sizes):
        make_dataset(base, name, n, n_repeats, n_folds, seed=i)
    return base


def done_unit(base, dataset, config, repeat, fold, quick=False, members=None):
    directory = runner.unit_dir(base, dataset, config, repeat, fold, quick)
    directory.mkdir(parents=True, exist_ok=True)
    members = configs.n_members(quick) if members is None else members
    (directory / "result.json").write_text(json.dumps(
        {"members": members, "interface": runner.INTERFACE}))


def done_fold(base, dataset, name, repeat, fold, quick=False):
    path = runner.sklearn_result_path(base, dataset, name, repeat, fold, quick)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")


def snapshot(path):
    return sorted((str(p.relative_to(path)), p.stat().st_size
                   if p.is_file() else -1) for p in Path(path).rglob("*"))


def fake_sbatch(tmp_path, monkeypatch):
    "An ``sbatch`` that records its arguments and prints a job id"
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    script = bindir / "sbatch"
    script.write_text("#!/bin/sh\necho \"$@\" >> %s\necho 4242\n"
                      % (tmp_path / "sbatch.log"))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", "%s:%s" % (bindir, os.environ["PATH"]))
    return tmp_path / "sbatch.log"


@pytest.fixture
def no_queue(monkeypatch):
    monkeypatch.setattr(submit, "running_jobs", lambda **kw: [])
    monkeypatch.setattr(runner, "available_regressors",
                        lambda names=None: list(REGRESSORS))


# -- resources -------------------------------------------------------------

def test_resources():
    assert submit.MEMORY_FACTOR == 1.8 and submit.BASE_MB == 1500
    assert submit.member_mb(1000) == 58 + 1500
    assert submit.member_mb(64800) == 3733 + 1500
    assert submit.member_mb(1000, popsize=50) == 1 + 1500
    assert submit.resources(64800) == (8, 8 * 5233)
    # the cap of memory, and at least one worker
    assert submit.resources(64800, max_mem_mb=20000) == (3, 3 * 5233)
    assert submit.resources(64800, max_mem_mb=1000) == (1, 5233)
    assert submit.resources(1000, max_workers=2) == (2, 2 * 1558)
    # quick: no more workers than the three members
    assert submit.resources(1000, quick=True) == (3, 3 * 1501)


def test_array_spec():
    assert submit.array_spec([0, 1, 2, 5, 7, 8]) == "0-2,5,7-8"
    assert submit.array_spec([3]) == "3"


# -- the plan --------------------------------------------------------------

def test_plan_has_the_pending_tasks_only(tmp_path):
    base = make_base(tmp_path)
    manifest = submit.read_manifest(base)
    done_unit(base, "alpha", "default", 0, 1)
    done_unit(base, "alpha", "rnd-rnd", 0, 0, members=3)  # not finished
    done_fold(base, "alpha", "Ridge", 0, 0)
    for f in (0, 1):
        done_fold(base, "alpha", "Lasso", 0, f)
    jobs = submit.plan(base, manifest, ["alpha"], list(configs.CONFIGS),
                       stamp="S", regressors=REGRESSORS)
    evodag, sklearn = jobs
    assert evodag["kind"] == "evodag" and sklearn["kind"] == "sklearn"
    expected = [[c, 0, f] for c in configs.CONFIGS for f in (0, 1)
                if (c, f) != ("default", 1)]
    assert evodag["tasks"] == expected
    assert evodag["task_file"] == base / "logs" / "alpha.S-0.tasks.json"
    # the largest training part of the folds: 20 of 40
    assert evodag["n_train"] == 20
    assert evodag["workers"] == 8
    assert evodag["mem_mb"] == 8 * submit.member_mb(20)
    argv = evodag["argv"]
    assert argv[:3] == ["sbatch", "--parsable", "--job-name=reg-alpha"]
    assert "--array=0-%d" % (len(expected) - 1) in argv
    assert "--cpus-per-task=8" in argv
    assert "--root %s" % base.parent in argv[-1]
    assert "--task-file %s" % evodag["task_file"] in argv[-1]
    assert "--workers 8" in argv[-1] and "--quick" not in argv[-1]
    # Lasso is complete, Ridge misses one fold
    assert sklearn["tasks"] == [n for n in REGRESSORS if n != "Lasso"]
    lasso = REGRESSORS.index("Lasso")
    assert "--array=%s" % submit.array_spec(
        [i for i in range(len(REGRESSORS)) if i != lasso]) in sklearn["argv"]
    assert "--job-name=reg-alpha-sklearn" in sklearn["argv"]
    assert "--cpus-per-task=1" in sklearn["argv"]
    assert "--mem=%dM" % submit.SKLEARN_MB in sklearn["argv"]
    assert sklearn["argv"][-1].endswith(
        "--sklearn --regressor-index $SLURM_ARRAY_TASK_ID")
    # missing regressors are not submitted
    jobs = submit.plan(base, manifest, ["alpha"], ["default"], stamp="S",
                       regressors=["Lasso"])
    assert [j["kind"] for j in jobs] == ["evodag"]


def test_plan_chunks_at_max_array(tmp_path):
    base = make_base(tmp_path, sizes=(("alpha", 40),), n_repeats=2,
                     n_folds=2)
    manifest = submit.read_manifest(base)
    jobs = submit.plan(base, manifest, ["alpha"], list(configs.CONFIGS),
                       stamp="S", with_sklearn=False, max_array=5,
                       max_parallel=2)
    total = N_CONFIGS * 4
    assert [len(j["tasks"]) for j in jobs] == [5] * (total // 5) + (
        [total % 5] if total % 5 else [])
    tasks = [t for j in jobs for t in j["tasks"]]
    assert tasks == [[c, r, f] for c in configs.CONFIGS
                     for r in (0, 1) for f in (0, 1)]
    files = [j["task_file"].name for j in jobs]
    assert len(set(files)) == len(jobs)
    assert files[0] == "alpha.S-0.tasks.json"
    for job in jobs:
        assert "--array=0-%d%%2" % (len(job["tasks"]) - 1) in job["argv"]
        assert "--job-name=reg-alpha" in job["argv"]
    # --repeats 1 keeps the first repeat
    jobs = submit.plan(base, manifest, ["alpha"], ["default"], stamp="S",
                       repeats=1, regressors=REGRESSORS)
    assert jobs[0]["tasks"] == [["default", 0, 0], ["default", 0, 1]]
    assert "--repeats 1" in jobs[1]["argv"][-1]


def test_busy_datasets_are_skipped(tmp_path):
    base = make_base(tmp_path)
    manifest = submit.read_manifest(base)
    jobs = submit.plan(base, manifest, ["alpha", "beta"], ["default"],
                       busy={"reg-alpha", "reg-beta-sklearn"},
                       regressors=REGRESSORS)
    assert [(j["dataset"], j["kind"]) for j in jobs] == [
        ("alpha", "sklearn"), ("beta", "evodag")]


def test_smoke_selection(tmp_path, monkeypatch, capsys, no_queue):
    sizes = (("big", 90), ("s1", 41), ("s2", 42), ("s3", 43), ("s4", 44),
             ("s5", 45), ("mid", 80))
    base = make_base(tmp_path, sizes=sizes, n_repeats=2, n_folds=2)
    manifest = submit.read_manifest(base)
    assert submit.smoke_datasets(manifest) == ["s1", "s2", "s3", "s4", "s5"]
    before = snapshot(base)
    assert submit.main(["--dry-run", "--smoke", "--root",
                        str(tmp_path)]) == 0
    assert snapshot(base) == before
    out = capsys.readouterr().out.splitlines()
    commands = [x for x in out if x.startswith("sbatch")]
    notes = [x for x in out if x.startswith("#")]
    assert len(commands) == len(notes) == 10
    # heaviest first
    assert [c.split()[2] for c in commands[::2]] == [
        "--job-name=reg-s%d" % i for i in (5, 4, 3, 2, 1)]
    for command, note in zip(commands[::2], notes[::2]):
        assert "--quick" in command
        assert "--array=0-%d " % (N_CONFIGS - 1) in command
        assert "--cpus-per-task=3 " in command
        assert note.endswith(": " + " ".join(
            "%s:r0-f0" % c for c in configs.CONFIGS))
    for command in commands[1::2]:
        assert "--quick --sklearn --repeat 0 --fold 0 " in command
        assert "--array=0-%d " % (len(REGRESSORS) - 1) in command


def test_dry_run_writes_nothing(tmp_path, capsys, no_queue):
    base = make_base(tmp_path)
    before = snapshot(tmp_path)
    assert submit.main(["--dry-run", "--root", str(tmp_path)]) == 0
    assert snapshot(tmp_path) == before
    assert not (base / "logs").exists()
    out = capsys.readouterr().out.splitlines()
    commands = [x for x in out if x.startswith("sbatch")]
    assert len(commands) == 4
    # beta (60 examples) before alpha (40)
    assert "--job-name=reg-beta " in commands[0]
    assert "--job-name=reg-beta-sklearn " in commands[1]
    assert submit.main(["--dry-run", "--root", str(tmp_path), "--datasets",
                        "alpha", "--configs", "default", "ads-rnd",
                        "--no-sklearn", "--quick", "--max-array", "3"]) == 0
    out = capsys.readouterr().out.splitlines()
    commands = [x for x in out if x.startswith("sbatch")]
    notes = [x for x in out if x.startswith("#")]
    assert len(commands) == 2
    assert notes[0].endswith(": default:r0-f0 default:r0-f1 ads-rnd:r0-f0")
    assert notes[1].endswith(": ads-rnd:r0-f1")
    assert snapshot(tmp_path) == before
    with pytest.raises(SystemExit):
        submit.main(["--dry-run", "--root", str(tmp_path), "--configs",
                     "nvs-rnd"])
    with pytest.raises(SystemExit):
        submit.main(["--dry-run", "--root", str(tmp_path), "--datasets",
                     "gamma"])
    capsys.readouterr()


def test_nothing_to_submit_when_everything_is_done(tmp_path, capsys,
                                                   no_queue):
    base = make_base(tmp_path, sizes=(("alpha", 40),))
    for f in (0, 1):
        done_unit(base, "alpha", "default", 0, f)
        for name in REGRESSORS:
            done_fold(base, "alpha", name, 0, f)
    assert submit.main(["--dry-run", "--root", str(tmp_path), "--configs",
                        "default"]) == 0
    assert capsys.readouterr().out.strip() == "nothing to submit"


def test_real_submission_and_the_missing_sbatch(tmp_path, monkeypatch,
                                                capsys, no_queue):
    base = make_base(tmp_path)
    monkeypatch.setattr(submit.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="sbatch is not on the PATH"):
        submit.main(["--root", str(tmp_path)])
    monkeypatch.undo()
    monkeypatch.setattr(submit, "running_jobs", lambda **kw: [])
    monkeypatch.setattr(runner, "available_regressors",
                        lambda names=None: list(REGRESSORS))
    monkeypatch.setattr(submit, "timestamp", lambda: "20300101-000000")
    log = fake_sbatch(tmp_path, monkeypatch)
    assert submit.main(["--root", str(tmp_path), "--configs", "default",
                        "rnd-rnd", "--datasets", "alpha"]) == 0
    task_file = base / "logs" / "alpha.20300101-000000-0.tasks.json"
    assert json.loads(task_file.read_text()) == [
        ["default", 0, 0], ["default", 0, 1], ["rnd-rnd", 0, 0],
        ["rnd-rnd", 0, 1]]
    lines = log.read_text().splitlines()
    assert len(lines) == 2 and "--job-name=reg-alpha" in lines[0]
    records = [json.loads(x) for x in
               (base / "logs" / "submissions.jsonl").read_text().splitlines()]
    assert [r["kind"] for r in records] == ["evodag", "sklearn"]
    assert records[0]["job_id"] == "4242"
    assert records[0]["task_file"] == str(task_file)
    capsys.readouterr()


def test_the_task_file_drives_run(tmp_path, monkeypatch, no_queue):
    "The tasks written by submit are read back by run.py"
    base = make_base(tmp_path, sizes=(("alpha", 40),))
    monkeypatch.setattr(submit, "timestamp", lambda: "S")
    fake_sbatch(tmp_path, monkeypatch)
    assert submit.main(["--root", str(tmp_path), "--configs", "sim-fit",
                        "--no-sklearn"]) == 0
    calls = []
    monkeypatch.setattr(runner, "run_evodag_unit",
                        lambda *args: calls.append(args[1:5]) or 0)
    for index in (0, 1):
        runner.main(["--dataset", "alpha", "--root", str(tmp_path),
                     "--task-file",
                     str(base / "logs" / "alpha.S-0.tasks.json"),
                     "--task-index", str(index)])
    assert calls == [("alpha", "sim-fit", 0, 0), ("alpha", "sim-fit", 0, 1)]


# -- the queue -------------------------------------------------------------

def test_squeue(monkeypatch):
    monkeypatch.setattr(submit.shutil, "which", lambda name: "/bin/squeue")

    class Done:
        returncode = 0
        stdout = b"reg-alpha RUNNING\necj-iris PENDING\nreg-beta-sklearn R\n"
        stderr = b""
    monkeypatch.setattr(submit.subprocess, "run", lambda *a, **k: Done())
    assert submit.running_jobs() == ["reg-alpha", "reg-beta-sklearn"]

    class Failed:
        returncode = 1
        stdout = b""
        stderr = b"slurm_load_jobs error"
    monkeypatch.setattr(submit.subprocess, "run", lambda *a, **k: Failed())
    with pytest.raises(SystemExit, match="nothing was submitted"):
        submit.running_jobs(retries=1, pause=0)

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("squeue", 60)
    monkeypatch.setattr(submit.subprocess, "run", timeout)
    with pytest.raises(SystemExit):
        submit.running_jobs(retries=0)
    monkeypatch.setattr(submit.shutil, "which", lambda name: None)
    assert submit.running_jobs() == []


def test_a_squeue_failure_submits_nothing(tmp_path, monkeypatch, capsys):
    make_base(tmp_path)
    log = fake_sbatch(tmp_path, monkeypatch)

    def failing(**kwargs):
        raise SystemExit("squeue failed: x; nothing was submitted")
    monkeypatch.setattr(submit, "running_jobs", failing)
    with pytest.raises(SystemExit):
        submit.main(["--root", str(tmp_path)])
    assert not log.exists()


# -- status and wait -------------------------------------------------------

def test_status(tmp_path, monkeypatch, capsys):
    base = make_base(tmp_path)
    done_unit(base, "alpha", "default", 0, 0)
    directory = runner.unit_dir(base, "alpha", "default", 0, 1)
    directory.mkdir(parents=True)
    (directory / "member-0.json").write_text("{}")
    directory = runner.unit_dir(base, "alpha", "rnd-rnd", 0, 0)
    directory.mkdir(parents=True)
    (directory / "member-3.error.txt").write_text("boom")
    done_fold(base, "alpha", "Ridge", 0, 0)
    monkeypatch.setattr(submit, "running_jobs",
                        lambda **kw: ["reg-alpha", "reg-gamma"])
    assert submit.main(["--status", "--root", str(tmp_path), "--configs",
                        "default", "rnd-rnd"]) == 0
    out = capsys.readouterr().out
    assert "alpha (2 folds); in the queue: reg-alpha" in out
    assert "default           1/2 finished, 1 partial, 0 failed, 0 missing" \
        in out
    assert "rnd-rnd           0/2 finished, 0 partial, 1 failed, 1 missing" \
        in out
    n = len(configs.SKLEARN_NAMES)
    assert "1/%d regressor folds" % (2 * n) in out
    assert ("total: 1/8 units finished, 1 partial, 1 failed, 5 missing; "
            "1/%d regressor folds; 2 jobs" % (4 * n)) in out


def test_wait(tmp_path, monkeypatch, capsys):
    make_base(tmp_path)
    queues = [["reg-alpha"], []]
    monkeypatch.setattr(submit, "running_jobs",
                        lambda **kw: queues.pop(0))
    monkeypatch.setattr(submit.time, "sleep", lambda s: None)
    assert submit.main(["--wait", "600", "--root", str(tmp_path),
                        "--configs", "default"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("queue: 0 jobs left; units finished 0/4")
    assert not queues


def test_missing_manifest(tmp_path):
    with pytest.raises(SystemExit, match="manifest.json"):
        submit.main(["--dry-run", "--root", str(tmp_path)])


def test_powmul_dry_run_submits_only_its_units(tmp_path, capsys, no_queue):
    base = make_base(tmp_path)
    before = snapshot(tmp_path)
    assert submit.main(["--dry-run", "--root", str(tmp_path), "--configs",
                        "prs-fit-pow", "--repeats", "1", "--no-sklearn"]) == 0
    out = capsys.readouterr().out.splitlines()
    commands = [x for x in out if x.startswith("sbatch")]
    notes = [x for x in out if x.startswith("#")]
    assert len(commands) == 2
    for note in notes:
        assert note.endswith(": prs-fit-pow:r0-f0 prs-fit-pow:r0-f1")
    assert snapshot(tmp_path) == before
    assert not (base / "logs").exists()
    # the default list does not include it
    assert submit.main(["--dry-run", "--root", str(tmp_path), "--datasets",
                        "alpha", "--no-sklearn"]) == 0
    out = capsys.readouterr().out
    assert "prs-fit-pow" not in out
    assert N_CONFIGS == 21
    with pytest.raises(SystemExit):
        submit.main(["--dry-run", "--root", str(tmp_path), "--configs",
                     "rnd-rnd-pow"])
    capsys.readouterr()
