"""Tests of ``benchmarks/regression/datasets.py``. Nothing is downloaded and
everything is written in ``tmp_path``."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location(
        "regression_datasets",
        ROOT / "benchmarks" / "regression" / "datasets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ds = load_script()

ARFF = """% a comment
@relation 'toy data'
@attribute 'num' numeric
@attribute count integer
@attribute "colour" {'red','green', 'dark blue'}
@attribute note string
@attribute id numeric
@attribute leak real
@attribute target REAL

@data
1.5,3,'red','hello, world',10,7,1.0
?,4,"dark blue",plain,11,8,2.0
% another comment
2.5,?,?,'a b',12,9,3.0
3.5,6,green,?,13,10,4.0
"""


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf8")
    return path


def test_arff_reader(tmp_path):
    relation, attributes, rows = ds.read_arff(write(tmp_path / "a.arff",
                                                    ARFF))
    assert relation == "toy data"
    assert [a[0] for a in attributes] == ["num", "count", "colour", "note",
                                          "id", "leak", "target"]
    assert attributes[0][1] == "numeric" and attributes[1][1] == "numeric"
    assert attributes[2][1] == ["red", "green", "dark blue"]
    assert attributes[3][1] == "string"
    assert rows[0] == ["1.5", "3", "red", "hello, world", "10", "7", "1.0"]
    assert rows[1][0] is None and rows[1][2] == "dark blue"
    assert rows[2][1] is None and rows[2][2] is None and rows[2][3] == "a b"
    assert rows[3][3] is None and len(rows) == 4


def test_a_quoted_question_mark_is_a_value():
    assert ds.split_fields("'?',?") == [("?", True), ("?", False)]


def test_sparse_arff_is_rejected(tmp_path):
    text = "@relation s\n@attribute a numeric\n@data\n{0 1}\n"
    with pytest.raises(ValueError, match="sparse"):
        ds.read_arff(write(tmp_path / "s.arff", text))


def test_columns(tmp_path):
    _, attributes, rows = ds.read_arff(write(tmp_path / "a.arff", ARFF))
    X, y, names, categorical = ds.encode(attributes, rows, "target",
                                         drop=["id", "leak"])
    assert names == ["num", "count", "colour", "note"]
    assert categorical.tolist() == [False, False, True, True]
    assert y.tolist() == [1.0, 2.0, 3.0, 4.0] and y.dtype == np.float64
    assert X.dtype == np.float64 and X.shape == (4, 4)
    assert np.isnan(X[1, 0]) and np.isnan(X[2, 1])
    # sorted distinct values: ?, dark blue, green, red
    assert X[:, 2].tolist() == [3, 1, 0, 2]
    # ?, a b, hello, world, plain
    assert X[:, 3].tolist() == [2, 3, 1, 0]


def test_a_missing_target_is_an_error(tmp_path):
    text = "@relation t\n@attribute a numeric\n@attribute y numeric\n" \
           "@data\n1,2\n3,?\n"
    _, attributes, rows = ds.read_arff(write(tmp_path / "t.arff", text))
    with pytest.raises(ValueError, match="missing"):
        ds.encode(attributes, rows, "y")


def splits_text(entries):
    lines = ["@relation x_splits", "@attribute type {TRAIN,TEST}",
             "@attribute rowid numeric", "@attribute repeat numeric",
             "@attribute fold numeric", "@data"]
    lines += ["%s,%d,%d,%d" % e for e in entries]
    return "\n".join(lines) + "\n"


def cv_entries(assignment):
    "``assignment[r][i]`` is the test fold of example ``i`` in repeat ``r``"
    out = []
    for r, folds in enumerate(assignment):
        for f in sorted(set(folds)):
            for i, g in enumerate(folds):
                out.append(("TEST" if g == f else "TRAIN", i, r, f))
    return out


def test_cross_validation_splits(tmp_path):
    assignment = [[0, 1, 2, 0, 1, 2, 0], [2, 2, 1, 1, 0, 0, 0]]
    path = write(tmp_path / "s.arff", splits_text(cv_entries(assignment)))
    test_fold, n_repeats, n_folds = ds.read_splits(path, 7)
    assert (n_repeats, n_folds) == (2, 3)
    assert test_fold.dtype == np.int16
    assert test_fold.tolist() == assignment


def test_holdout_splits(tmp_path):
    entries = [("TEST" if i in (1, 3) else "TRAIN", i, 0, 0)
               for i in range(5)]
    path = write(tmp_path / "h.arff", splits_text(entries))
    test_fold, n_repeats, n_folds = ds.read_splits(path, 5)
    assert (n_repeats, n_folds) == (1, 1)
    assert test_fold.tolist() == [[-1, 0, -1, 0, -1]]


def test_train_must_be_the_complement_of_test(tmp_path):
    entries = cv_entries([[0, 1, 0, 1]])
    entries = [e for e in entries if not (e[0] == "TRAIN" and e[1] == 3)]
    path = write(tmp_path / "bad.arff", splits_text(entries))
    with pytest.raises(ValueError, match="complement"):
        ds.read_splits(path, 4)


def test_split_imputes_with_the_training_median():
    X = np.array([[1.0, np.nan], [np.nan, np.nan], [3.0, 5.0],
                  [100.0, np.nan], [np.nan, 7.0]])
    data = {"X": X, "y": np.arange(5.0),
            "test_fold": np.array([[0, 1, 1, 0, 1]], dtype=np.int16)}
    X_train, X_test, y_train, y_test = ds.split(data, 0, 0)
    # train rows 1, 2, 4; test rows 0, 3
    assert y_train.tolist() == [1, 2, 4] and y_test.tolist() == [0, 3]
    assert X_train.tolist() == [[3.0, 6.0], [3.0, 5.0], [3.0, 7.0]]
    assert X_test.tolist() == [[1.0, 6.0], [100.0, 6.0]]
    # a column whose training values are all missing becomes 0
    X_train, X_test, _, _ = ds.split(data, 0, 1)
    assert X_train[:, 1].tolist() == [0.0, 0.0]
    assert X_test.tolist() == [[50.5, 0.0], [3.0, 5.0], [50.5, 7.0]]
    assert np.isfinite(X_train).all() and np.isfinite(X_test).all()
    assert np.isnan(data["X"]).sum() == 5  # the data are not modified


def fake_openml(tmp_path, monkeypatch, n_instances=4, n_features=5,
                broken=()):
    """Serve the toy dataset as every task of ``specs`` through a patched
    ``download``."""
    data = write(tmp_path / "serve" / "data.arff", ARFF)
    splits = write(tmp_path / "serve" / "splits.arff",
                   splits_text(cv_entries([[0, 1, 0, 1]])))
    md5 = hashlib.md5(data.read_bytes()).hexdigest()

    def download(url, dest, retries=3, pause=5.0):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if any(b in url for b in broken):
            raise OSError("unreachable %s" % url)
        if "/task/" in url:
            document = {"task": {"input": [
                {"name": "source_data",
                 "data_set": {"data_set_id": int(url.rsplit("/", 1)[1]) - 990,
                              "target_feature": "target"}},
                {"name": "estimation_procedure",
                 "estimation_procedure": {
                     "type": "crossvalidation",
                     "data_splits_url": "https://x/splits.arff",
                     "parameter": [{"name": "number_repeats", "value": "1"},
                                   {"name": "number_folds", "value": "2"}]}}]}}
            dest.write_text(json.dumps(document))
        elif "/qualities/" in url:
            dest.write_text(json.dumps({"data_qualities": {"quality": [
                {"name": "NumberOfInstances", "value": str(n_instances)},
                {"name": "NumberOfFeatures", "value": str(n_features)}]}}))
        elif "/data/" in url and "json" in url:
            dest.write_text(json.dumps({"data_set_description": {
                "url": "https://x/data.arff", "md5_checksum": md5,
                "format": "ARFF", "default_target_attribute": "target",
                "ignore_attribute": "leak", "row_id_attribute": "id"}}))
        elif url.endswith("data.arff"):
            dest.write_bytes(data.read_bytes())
        elif url.endswith("splits.arff"):
            dest.write_bytes(splits.read_bytes())
        else:
            raise AssertionError(url)
        return dest

    monkeypatch.setattr(ds, "download", download)
    specs = [ds._spec("toy%d" % k, 1000 + k, 10 + k, "target", md5)
             for k in range(2)]
    monkeypatch.setattr(ds, "SPECS", specs)
    return specs


def test_end_to_end(tmp_path, monkeypatch):
    specs = fake_openml(tmp_path, monkeypatch)
    root = tmp_path / "out" / "regression"
    assert ds.run(specs, root) == []
    with np.load(root / "data" / "toy0.npz") as npz:
        data = {k: npz[k] for k in npz.files}
    assert data["X"].dtype == np.float64 and data["X"].shape == (4, 4)
    assert data["y"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert data["feature_names"].tolist() == ["num", "count", "colour",
                                              "note"]
    assert data["categorical"].tolist() == [False, False, True, True]
    assert data["test_fold"].tolist() == [[0, 1, 0, 1]]
    assert int(data["task_id"]) == 1000
    assert str(data["estimation_procedure"]) == "crossvalidation 1x2"
    X_train, X_test, _, _ = ds.split(data, 0, 0)
    assert np.isfinite(X_train).all() and np.isfinite(X_test).all()
    manifest = json.loads((root / "data" / "manifest.json").read_text())
    assert [e["name"] for e in manifest] == ["toy0", "toy1"]
    entry = manifest[0]
    assert entry["n_examples"] == 4 and entry["n_variables"] == 4
    # n_missing counts the NaN of X (a missing nominal value is a category)
    assert entry["n_categorical"] == 2 and entry["n_missing"] == 2
    assert (entry["n_repeats"], entry["n_folds"]) == (1, 2)
    assert entry["differences"] == []
    assert entry["y_mean"] == 2.5
    # a second run does nothing
    monkeypatch.setattr(ds, "fetch", lambda *a: pytest.fail("fetched"))
    assert ds.run(specs, root) == []


def test_differences_with_openml(tmp_path, monkeypatch):
    specs = fake_openml(tmp_path, monkeypatch, n_instances=5, n_features=9)
    root = tmp_path / "regression"
    assert ds.run(specs[:1], root) == []
    entry = ds.read_manifest(root)["toy0"]
    assert any("NumberOfInstances 5" in d for d in entry["differences"])
    assert any("NumberOfFeatures 9" in d for d in entry["differences"])


def test_a_failing_dataset_does_not_stop_the_others(tmp_path, monkeypatch):
    specs = fake_openml(tmp_path, monkeypatch, broken=("/task/1000",))
    root = tmp_path / "regression"
    assert ds.run(specs, root) == ["toy0"]
    manifest = ds.read_manifest(root)
    assert "error" in manifest["toy0"] and "error" not in manifest["toy1"]
    assert ds.main(["--root", str(tmp_path)]) == 1


def test_a_digest_mismatch_raises(tmp_path, monkeypatch):
    specs = fake_openml(tmp_path, monkeypatch)
    bad = ds._spec("toy0", 1000, 10, "target", specs[0].md5,
                   sha256_data="0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        ds.fetch(bad, tmp_path / "regression")
    bad = ds._spec("toy1", 1001, 11, "target", "0" * 32)
    with pytest.raises(ValueError, match="md5"):
        ds.fetch(bad, tmp_path / "regression")
    path = write(tmp_path / "f.txt", "x")
    with pytest.raises(ValueError):
        ds.check_digest(path, "1" * 64)
    assert ds.check_digest(path, hashlib.sha256(b"x").hexdigest())


def test_the_specification():
    assert len(ds.SPECS) == 35
    assert len({s.name for s in ds.SPECS}) == 35
    assert len({s.task_id for s in ds.SPECS}) == 35
    assert len({s.data_id for s in ds.SPECS}) == 35
    for spec in ds.SPECS:
        assert len(spec.md5) == 32
        assert spec.sha256_data and len(spec.sha256_data) == 64
        assert spec.sha256_splits and len(spec.sha256_splits) == 64


def test_compare_suite():
    study = {"tasks": {"task_id": [s.task_id for s in ds.SPECS]},
             "data": {"data_id": [s.data_id for s in ds.SPECS]}}
    assert ds.compare_suite(study) == []
    study["tasks"]["task_id"] = study["tasks"]["task_id"][1:] + [1]
    differences = ds.compare_suite(study)
    assert any("task 1 is in the study" in d for d in differences)
    assert any("%d is in SPECS" % ds.SPECS[0].task_id in d
               for d in differences)


def test_root_resolution(tmp_path):
    env = {"EVODAG_EXPERIMENTS": str(tmp_path / "env")}
    assert ds.resolve_root(tmp_path / "cli", env) == \
        tmp_path / "cli" / "regression"
    assert ds.resolve_root(None, env) == tmp_path / "env" / "regression"
    assert ds.resolve_root(None, {}) == ROOT / "experiments" / "regression"


def test_only_the_standard_library_and_numpy():
    source = (ROOT / "benchmarks" / "regression" / "datasets.py").read_text()
    for name in ("pandas", "openml", "arff", "sklearn", "pmlb", "scipy"):
        assert "import %s" % name not in source
        assert "from %s" % name not in source
