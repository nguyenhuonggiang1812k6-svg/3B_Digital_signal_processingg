"""Đọc tín hiệu .npy (complex64 [1, N]) trong cuas_common: kiểm tra định dạng, fs, mã lỗi Baseline."""
import json

import numpy as np
import pytest

from common.cuas_common import (REPO_ROOT, BaselineError, list_signal_files, load_sample, manifest_fs,
                                read_iq_npy, signal_path_for)


def _save(path, arr, **kw):
    np.save(path, arr, **kw)
    return path


def test_read_iq_npy_roundtrip(tmp_path):
    x = (np.arange(1000) + 1j * np.arange(1000)[::-1]).astype(np.complex64)[None, :]
    y = read_iq_npy(_save(tmp_path / "s.npy", x))
    assert y.dtype == np.complex64
    assert y.shape == (1, 1000)
    assert np.array_equal(y, x)


def test_read_iq_npy_accepts_1d_complex128(tmp_path):
    x = np.exp(1j * np.linspace(0.0, 10.0, 1000))                 # complex128, shape (1000,)
    y = read_iq_npy(_save(tmp_path / "s.npy", x))
    assert y.dtype == np.complex64
    assert y.shape == (1, 1000)
    assert np.allclose(y[0], x, atol=1e-6)


@pytest.mark.parametrize("arr", [
    np.zeros((1000, 2)),                       # I/Q số thực xếp 2 cột
    np.zeros((2, 1000)),                       # I/Q số thực xếp 2 hàng
    np.zeros((2, 1000), np.complex64),         # 2 tín hiệu trong 1 file
    np.zeros((1, 100), np.complex64),          # ngắn hơn 1 cửa sổ STFT (128)
    np.zeros((1, 10, 100), np.complex64),      # 3 chiều
], ids=["real_Nx2", "real_2xN", "complex_2xN", "short", "3d"])
def test_read_iq_npy_rejects_bad_shape_or_real(tmp_path, arr):
    with pytest.raises(BaselineError) as e:
        read_iq_npy(_save(tmp_path / "s.npy", arr))
    assert e.value.code == "invalid_tensor_shape"


def test_read_iq_npy_rejects_pickled_object(tmp_path):
    p = _save(tmp_path / "s.npy", np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(BaselineError) as e:
        read_iq_npy(p)
    assert e.value.code == "invalid_tensor_shape"


def test_read_iq_npy_rejects_not_a_numpy_file(tmp_path):
    p = tmp_path / "s.npy"
    p.write_bytes(b"t_s,I,Q\n0,1,2\n")
    with pytest.raises(BaselineError) as e:
        read_iq_npy(p)
    assert e.value.code == "invalid_tensor_shape"


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_read_iq_npy_rejects_nan(tmp_path, bad):
    x = np.ones((1, 1000), np.complex64)
    x[0, 500] = bad
    with pytest.raises(BaselineError) as e:
        read_iq_npy(_save(tmp_path / "s.npy", x))
    assert e.value.code == "corrupted_data_nan"


def test_load_sample_npy_fs_priority(tmp_path):
    x = np.ones((1, 1000), np.complex64)
    p = _save(tmp_path / "STR_20261216_101.npy", x)
    meta, y = load_sample(p)                                        # không có manifest → 10 kHz
    assert meta["sample_id"] == "STR_20261216_101"
    assert meta["fs"] == 10000.0
    assert meta["snr_db"] is None
    assert np.array_equal(y, x)
    (tmp_path / "manifest.json").write_text(json.dumps({"fs_hz": 20000}), encoding="utf-8")
    assert load_sample(p)[0]["fs"] == 20000.0                        # manifest.json cùng thư mục
    assert load_sample(p, fs=100000.0)[0]["fs"] == 100000.0          # --fs thắng manifest


@pytest.mark.parametrize("bad", [0, -5, "10 kHz", None])
def test_manifest_fs_rejects_bad_value(tmp_path, bad):
    (tmp_path / "manifest.json").write_text(json.dumps({"fs_hz": bad}), encoding="utf-8")
    with pytest.raises(BaselineError) as e:
        manifest_fs(tmp_path)
    assert e.value.code == "out_of_range_parameter"


def test_manifest_fs_missing(tmp_path):
    assert manifest_fs(tmp_path) is None                             # không có manifest.json
    (tmp_path / "manifest.json").write_text(json.dumps({"dataset": "khac"}), encoding="utf-8")
    assert manifest_fs(tmp_path) is None                             # manifest không có fs_hz


def test_load_sample_npy_gt_mismatch(tmp_path):
    p = _save(tmp_path / "STR_20261216_101.npy", np.ones((1, 1000), np.complex64))
    gt = tmp_path / "STR_20261216_101_gt.json"
    gt.write_text(json.dumps({"sample_id": "STR_20261216_999", "class": "uav"}), encoding="utf-8")
    with pytest.raises(BaselineError) as e:
        load_sample(p, gt)
    assert e.value.code == "mismatch_id"


def test_load_sample_csv_fs_check():
    p = REPO_ROOT / "data" / "baseline" / "STR_20261208_001.csv"
    assert abs(load_sample(p)[0]["fs"] - 10000.0) < 1.0                      # như cũ: fs đo từ cột t_s
    assert abs(load_sample(p, fs=10000.0)[0]["fs"] - 10000.0) < 1.0
    with pytest.raises(BaselineError) as e:
        load_sample(p, fs=100000.0)
    assert e.value.code == "out_of_range_parameter"


def test_list_signal_files(tmp_path):
    _save(tmp_path / "c.npy", np.ones((1, 200), np.complex64))
    _save(tmp_path / "a.npy", np.ones((1, 200), np.complex64))
    for name in ("b.csv", "danh_sach_mau_eval.csv", "manifest.json", "README.md"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    assert [p.name for p in list_signal_files(tmp_path)] == ["a.npy", "b.csv", "c.npy"]


def test_signal_path_for(tmp_path):
    for name in ("S1.npy", "S1.csv", "S2.csv"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    assert signal_path_for(tmp_path, "S1") == tmp_path / "S1.npy"
    assert signal_path_for(tmp_path, "S2") == tmp_path / "S2.csv"
    with pytest.raises(FileNotFoundError):
        signal_path_for(tmp_path, "S3")


@pytest.mark.parametrize("bad", [0.0, -10000.0])
def test_load_sample_rejects_nonpositive_fs(tmp_path, bad):
    p = _save(tmp_path / "STR_20261216_101.npy", np.ones((1, 1000), np.complex64))
    with pytest.raises(BaselineError) as e:
        load_sample(p, fs=bad)
    assert e.value.code == "out_of_range_parameter"


def test_read_iq_npy_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):                         # thiếu tệp → exit 2, không phải lỗi định dạng
        read_iq_npy(tmp_path / "khong_co.npy")
