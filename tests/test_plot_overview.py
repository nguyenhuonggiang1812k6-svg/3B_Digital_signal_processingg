"""Hình tổng quan bộ dữ liệu: --dpi để bộ 100 mẫu không thành file PNG hàng chục MB."""
import shutil
import struct
import sys

import numpy as np

from common.cuas_common import REPO_ROOT, read_iq_csv

sys.path.insert(0, str(REPO_ROOT / "src" / "data_generator" / "baseline"))
import plot_dataset_overview as ov  # noqa: E402


def _png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])                       # IHDR: rộng, cao [px]


def test_overview_dpi_option(tmp_path):
    data, gt = tmp_path / "data", tmp_path / "gt"
    data.mkdir()
    gt.mkdir()
    for sid in ("STR_20261208_001", "STR_20261208_003"):
        x, _ = read_iq_csv(REPO_ROOT / "data" / "baseline" / f"{sid}.csv")
        np.save(data / f"{sid}.npy", x)
        shutil.copy(REPO_ROOT / "data" / "tests" / f"{sid}_gt.json", gt)
    out = tmp_path / "ov.png"
    assert ov.main(["--data-dir", str(data), "--gt-dir", str(gt), "--ncol", "2", "--dpi", "40", "--out", str(out)]) == 0
    assert _png_size(out) == (224, 92)                              # figsize (2·2.8, 1·2.3) inch × 40 dpi
