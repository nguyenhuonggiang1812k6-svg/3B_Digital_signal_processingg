"""CLI thuật toán + evaluator chạy thẳng trên file .npy; đường CSV của baseline giữ nguyên kết quả."""
import csv
import shutil

import numpy as np

from algorithm import run_batch, run_detection
from common.cuas_common import REPO_ROOT, load_json, read_iq_csv
from evaluator import evaluate

CFG = str(REPO_ROOT / "configs" / "stft_hanning_128.json")
BASE = REPO_ROOT / "data" / "baseline"
PRED = REPO_ROOT / "artifacts" / "predictions"


def _to_npy(sid, folder):
    x, _ = read_iq_csv(BASE / f"{sid}.csv")
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{sid}.npy"
    np.save(p, x)
    return p


def test_run_detection_npy_matches_csv(tmp_path):
    p = _to_npy("STR_20261208_003", tmp_path / "data")
    out = tmp_path / "out.json"
    assert run_detection.main(["--input", str(p), "--config", CFG, "--output", str(out)]) == 0
    got, ref = load_json(out), load_json(PRED / "STR_20261208_003.json")
    assert got["sample_id"] == "STR_20261208_003"
    assert got["predicted_class"] == ref["predicted_class"] == "uav"
    assert got["micro_doppler_bandwidth_hz"] == ref["micro_doppler_bandwidth_hz"]


def test_run_detection_bad_npy_exit3(tmp_path):
    bad = tmp_path / "STR_20261216_101.npy"
    np.save(bad, np.zeros((1, 10000)))                          # số thực → sai định dạng
    out = str(tmp_path / "out.json")
    assert run_detection.main(["--input", str(bad), "--config", CFG, "--output", out]) == 3
    missing = str(tmp_path / "STR_20261216_999.npy")
    assert run_detection.main(["--input", missing, "--config", CFG, "--output", out]) == 2


def test_run_detection_fs_option(tmp_path, capsys):
    p = _to_npy("STR_20261208_003", tmp_path / "data")
    out = tmp_path / "out.json"
    rc = run_detection.main(["--input", str(p), "--config", CFG, "--output", str(out), "--fs", "100000"])
    assert rc == 0
    assert "khác 10000 Hz lúc dò T0" in capsys.readouterr().err


def test_run_batch_fs_option(tmp_path, capsys):
    _to_npy("STR_20261208_003", tmp_path / "data")
    assert run_batch.main(["--data-dir", str(tmp_path / "data"), "--config", CFG,
                           "--out-dir", str(tmp_path / "pred"), "--fs", "100000"]) == 0
    assert "khác 10000 Hz lúc dò T0" in capsys.readouterr().err
    assert (tmp_path / "pred" / "STR_20261208_003.json").exists()


def test_batch_and_evaluate_npy(tmp_path):
    data, gt, pred, out = (tmp_path / d for d in ("data", "gt", "pred", "eval"))
    gt.mkdir()
    for sid in ("STR_20261208_001", "STR_20261208_003"):         # 001 = chim, 003 = drone
        _to_npy(sid, data)
        shutil.copy(REPO_ROOT / "data" / "tests" / f"{sid}_gt.json", gt)
    assert run_batch.main(["--data-dir", str(data), "--config", CFG, "--out-dir", str(pred)]) == 0
    assert evaluate.main(["--pred-dir", str(pred), "--gt-dir", str(gt), "--data-dir", str(data),
                          "--out-dir", str(out)]) == 0
    with open(out / "results.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["filename"] for r in rows] == ["STR_20261208_001.npy", "STR_20261208_003.npy"]
    assert load_json(out / "metrics.json")["accuracy_pct"] == 100.0


def test_baseline_csv_unchanged(tmp_path):
    assert run_batch.main(["--data-dir", str(BASE), "--config", CFG, "--out-dir", str(tmp_path)]) == 0
    refs = sorted(PRED.glob("STR_*.json"))
    assert len(refs) == 20
    for ref_path in refs:
        got, ref = load_json(tmp_path / ref_path.name), load_json(ref_path)
        assert got["predicted_class"] == ref["predicted_class"], ref_path.name
        assert got["micro_doppler_bandwidth_hz"] == ref["micro_doppler_bandwidth_hz"], ref_path.name
