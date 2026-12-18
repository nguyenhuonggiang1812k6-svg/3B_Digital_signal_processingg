"""Generator advanced hard_100pts: ghi .npy + manifest.json (không nhãn), nhãn + bảng tóm tắt sang thư mục nhãn."""
import csv
import json
import sys

import pytest

from common.cuas_common import REPO_ROOT, load_json, read_iq_npy

sys.path.insert(0, str(REPO_ROOT / "src" / "data_generator" / "advanced"))
import generate_100pts as gen  # noqa: E402

CFG_PATH = REPO_ROOT / "configs" / "advanced_100pts_hard_generator.json"


def _cfg(n_eval=2, n_train=1):
    cfg = load_json(CFG_PATH)
    cfg["agreed_supplement"]["n_samples_per_class_eval"] = n_eval
    cfg["agreed_supplement"]["n_samples_per_class_train"] = n_train
    return cfg


@pytest.fixture(scope="module")
def eval_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("adv")
    (tmp / "eval").mkdir()
    (tmp / "eval" / "STR_20261216_101.csv").write_text("t_s,I,Q\n", encoding="utf-8")         # file CSV cũ còn sót
    (tmp / "eval" / "danh_sach_mau_eval.csv").write_text("sample_id,class\n", encoding="utf-8")  # bảng cũ có nhãn
    gen.generate(_cfg(), "eval", tmp / "eval", tmp / "tests", 101)
    return tmp


def test_eval_dir_has_only_npy_and_manifest(eval_run):
    names = sorted(p.name for p in (eval_run / "eval").iterdir())
    assert names == [f"STR_20261216_{i}.npy" for i in range(101, 105)] + ["manifest.json"]


def test_eval_npy_is_complex64_1x10000(eval_run):
    for i in range(101, 105):
        x = read_iq_npy(eval_run / "eval" / f"STR_20261216_{i}.npy")
        assert x.shape == (1, 10000)
        assert x.dtype.name == "complex64"


def test_manifest_has_fs_and_ids_but_no_labels(eval_run):
    text = (eval_run / "eval" / "manifest.json").read_text(encoding="utf-8")
    man = json.loads(text)
    assert man["fs_hz"] == 10000.0
    assert man["shape"] == [1, 10000]
    assert man["dtype"] == "complex64"
    assert man["n_samples"] == 4
    assert man["sample_ids"] == [f"STR_20261216_{i}" for i in range(101, 105)]
    assert "uav" not in text and "bird" not in text


def test_labels_and_summary_go_to_tests_dir(eval_run):
    tests = eval_run / "tests"
    gts = [load_json(p) for p in sorted(tests.glob("*_gt.json"))]
    assert len(gts) == 4
    assert sorted(gt["class"] for gt in gts) == ["bird", "bird", "uav", "uav"]
    with open(tests / "danh_sach_mau_eval.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["file"] for r in rows] == [f"STR_20261216_{i}.npy" for i in range(101, 105)]
    assert sorted(r["class"] for r in rows) == ["bird", "bird", "uav", "uav"]


def test_train_split_keeps_summary_and_drops_old_csv(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    (train / "STR_20261216_601.csv").write_text("t_s,I,Q\n", encoding="utf-8")
    gen.generate(_cfg(), "train", train, train, 601)
    names = sorted(p.name for p in train.iterdir())
    assert names == ["STR_20261216_601.npy", "STR_20261216_601_gt.json", "STR_20261216_602.npy",
                     "STR_20261216_602_gt.json", "danh_sach_mau_train.csv", "manifest.json"]


def test_generate_is_deterministic(tmp_path):
    for d in ("a", "b"):
        gen.generate(_cfg(n_eval=1), "eval", tmp_path / d / "eval", tmp_path / d / "tests", 101)
    for name in ("STR_20261216_101.npy", "STR_20261216_102.npy", "manifest.json"):
        assert (tmp_path / "a" / "eval" / name).read_bytes() == (tmp_path / "b" / "eval" / name).read_bytes()
