"""
cuas_common.py — Thư viện dùng chung cho generator / algorithm / evaluator.

Mọi quy ước ở đây bám theo Baseline v1.0 (Baseline.xlsx, 3 nhóm thống nhất):
  - STFT: Hann, nperseg=128, noverlap=96 (75 %), hop=32, nfft=256
  - Gói dữ liệu: data/baseline/<sample_id>.csv  (tín hiệu: 3 cột t_s, I, Q — CHỈ nhận CSV)
                 data/baseline/<sample_id>.json (metadata)
                 data/tests/<sample_id>_gt.json (nhãn thật)
  - Mã lỗi validator: mismatch_id, invalid_tensor_shape, corrupted_data_nan,
                      out_of_range_parameter
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy import signal

C0 = 299_792_458.0  # tốc độ ánh sáng [m/s]

REPO_ROOT = Path(__file__).resolve().parents[2]

# ---- Thông số STFT chốt trong Baseline (dùng để kiểm tra cấu hình) ----------
BASELINE_STFT = {
    "window": "Hanning",
    "nperseg": 128,
    "noverlap": 96,
    "nfft": 256,
    "hop_size": 32,
}
SCHEMA_VERSION = "v1.0"
CLASSES = ("uav", "bird", "clutter")
SAMPLE_ID_RE = re.compile(r"^STR_\d{8}_\d{3}$")

# Dải hợp lệ của evaluator (sheet Evaluator_Metrics, điều kiện 4)
SNR_VALID_RANGE_DB = (-10.0, 30.0)


class BaselineError(Exception):
    """Lỗi có mã chuẩn theo Baseline (code = mismatch_id, ...)."""

    def __init__(self, code: str, msg: str):
        super().__init__(f"[{code}] {msg}")
        self.code = code


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------
def load_json(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def resolve_tensor_path(meta_path: Path, tensor_file) -> Path:
    """
    Tìm file tín hiệu của 1 mẫu, CHỈ quanh file metadata .json:
      1. tensor_file là đường dẫn tuyệt đối          → dùng luôn
      2. <thư mục .json>/<tensor_file>  nếu tồn tại   (đường dẫn tương đối tính từ thư mục .json)
      3. <thư mục .json>/<tên file của tensor_file>   (trường hợp bình thường: .csv nằm cạnh .json)
    Không dò sang thư mục khác của repo: thiếu file thì báo thiếu file (exit 2), tránh lặng lẽ
    đọc nhầm file trùng tên của nhóm mình khi chạy dữ liệu của nhóm khác.
    """
    tensor_file = Path(str(tensor_file))
    if tensor_file.is_absolute():
        return tensor_file
    folder = Path(meta_path).parent
    rel = folder / tensor_file
    return rel if rel.exists() else folder / tensor_file.name


# ---------------------------------------------------------------------------
# Tín hiệu dạng CSV: 3 cột t_s, I, Q  ⇄  tensor complex64 [1, N] = I + jQ
# ---------------------------------------------------------------------------
CSV_COLUMNS = ["t_s", "I", "Q"]


def save_tensor_csv(path, x, fs: float) -> None:
    """Ghi I/Q ra CSV. '%.9g' đủ để đọc lại float32 không sai 1 bit."""
    x = np.asarray(x).reshape(-1)
    t = np.arange(x.size) / fs
    np.savetxt(path, np.column_stack([t, x.real, x.imag]), delimiter=",",
               fmt=["%.6f", "%.9g", "%.9g"], header=",".join(CSV_COLUMNS), comments="")


def load_tensor_csv(path, fs: float | None = None) -> np.ndarray:
    """
    Đọc CSV (t_s, I, Q) → tensor complex64 shape [1, N].
    Lỗi định dạng được đổi sang mã lỗi Baseline:
      không phải .csv, sai dòng tiêu đề, cả file ≠ 3 cột   → invalid_tensor_shape
      một dòng thiếu/thừa ô, ô trống, chữ, NaN, Inf       → corrupted_data_nan
      t_s không tăng, bước thời gian không khớp fs (±1 %) → out_of_range_parameter
    """
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise BaselineError("invalid_tensor_shape",
                            f"chỉ nhận file .csv (3 cột t_s, I, Q), nhận được '{path.name}'")
    with open(path, "r", encoding="utf-8") as f:
        header = [h.strip() for h in f.readline().strip().split(",")]
    if header != CSV_COLUMNS:
        raise BaselineError("invalid_tensor_shape", f"dòng tiêu đề CSV phải là t_s,I,Q, nhận được {header}")
    try:
        d = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    except ValueError as e:
        raise BaselineError("corrupted_data_nan", f"CSV có ô trống hoặc giá trị không phải số ({e})")
    if d.shape[1] != 3 or d.shape[0] < 2:
        raise BaselineError("invalid_tensor_shape", f"CSV phải có 3 cột và ≥ 2 dòng, nhận được {d.shape}")
    if not np.all(np.isfinite(d)):
        raise BaselineError("corrupted_data_nan", "CSV chứa NaN/Inf")
    if fs is not None:
        # fs ước lượng từ cả bản ghi (N-1 bước / tổng thời gian): không bị ảnh hưởng bởi việc
        # t_s chỉ ghi 6 chữ số thập phân (quan trọng khi fs không chia hết 1 MHz, vd 44.1 kHz)
        span = d[-1, 0] - d[0, 0]
        if not span > 0:
            raise BaselineError("out_of_range_parameter", "cột t_s không tăng theo thời gian")
        fs_csv = (d.shape[0] - 1) / span
        if abs(fs_csv - fs) > 0.01 * fs:
            raise BaselineError("out_of_range_parameter",
                                f"bước thời gian trong CSV ứng với fs = {fs_csv:.0f} Hz, metadata ghi {fs:.0f} Hz")
    return (d[:, 1] + 1j * d[:, 2]).astype(np.complex64)[None, :]


# ---------------------------------------------------------------------------
# STFT theo Baseline
# ---------------------------------------------------------------------------
def check_stft_params(stft_cfg: dict) -> None:
    """Báo out_of_range_parameter nếu thông số STFT khác cấu hình chốt."""
    win = str(stft_cfg.get("window", "")).lower()
    if win not in ("hanning", "hann"):
        raise BaselineError("out_of_range_parameter", f"window={stft_cfg.get('window')} != Hanning")
    for k in ("nperseg", "noverlap", "nfft", "hop_size"):
        if int(stft_cfg.get(k, -1)) != BASELINE_STFT[k]:
            raise BaselineError("out_of_range_parameter", f"{k}={stft_cfg.get(k)} != {BASELINE_STFT[k]}")


def baseline_stft(x: np.ndarray, fs: float, stft_cfg: dict | None = None):
    """
    STFT hai phía (complex I/Q) theo Baseline.

    Trả về
      f   : trục Doppler [Hz], đã fftshift, dài nfft = 256, từ -fs/2 đến fs/2
      t   : tâm mỗi khung [s], bước hop/fs = 0.32 ms
      S   : ma trận phức [freq_bins, time_steps]
    """
    cfg = dict(BASELINE_STFT)
    if stft_cfg:
        cfg.update({k: stft_cfg[k] for k in ("nperseg", "noverlap", "nfft") if k in stft_cfg})
    f, t, S = signal.stft(
        x,
        fs=fs,
        window="hann",          # Hanning (periodic Hann của scipy)
        nperseg=cfg["nperseg"],
        noverlap=cfg["noverlap"],
        nfft=cfg["nfft"],
        return_onesided=False,  # tín hiệu phức → cần cả Doppler âm và dương
        boundary=None,
        padded=False,
        detrend=False,
        scaling="spectrum",
    )
    f = np.fft.fftshift(f)
    S = np.fft.fftshift(S, axes=0)
    return f, t, S


def to_db(p, floor=1e-20):
    return 10.0 * np.log10(np.maximum(p, floor))


# ---------------------------------------------------------------------------
# Validator — 4 điều kiện hợp lệ của Evaluator_Metrics
# ---------------------------------------------------------------------------
def validate_sample(meta_path, gt_path=None, check_tensor=True):
    """
    Kiểm tra 1 mẫu. Trả về (meta, x) nếu hợp lệ, ném BaselineError nếu không.
      1. Khớp khóa định danh  → mismatch_id
      2. Khớp cấu trúc mảng   → invalid_tensor_shape
      3. Lỗi khuyết số        → corrupted_data_nan
      4. Dải tham số hợp lệ   → out_of_range_parameter
    """
    meta_path = Path(meta_path)
    if not meta_path.exists():
        raise FileNotFoundError(meta_path)
    meta = load_json(meta_path)

    sid = meta.get("sample_id", "")
    # --- 1. sample_id ---------------------------------------------------
    if not SAMPLE_ID_RE.match(str(sid)):
        raise BaselineError("mismatch_id", f"sample_id '{sid}' sai định dạng STR_YYYYMMDD_XXX")
    if meta_path.stem != sid:
        raise BaselineError("mismatch_id", f"tên file metadata '{meta_path.stem}' != sample_id '{sid}'")
    tensor_path = resolve_tensor_path(meta_path, meta.get("tensor_file", ""))
    if tensor_path.stem != sid:
        raise BaselineError("mismatch_id", f"tensor_file '{tensor_path.name}' != sample_id '{sid}'")
    if gt_path is not None:
        gt_path = Path(gt_path)
        if not gt_path.exists():
            raise BaselineError("mismatch_id", f"thiếu ground truth {gt_path}")
        gt = load_json(gt_path)
        if gt.get("sample_id") != sid or gt_path.name != f"{sid}_gt.json":
            raise BaselineError("mismatch_id", f"ground truth '{gt_path.name}' không khớp '{sid}'")

    # --- 4. dải tham số ---------------------------------------------------
    fs = meta.get("fs")
    if not isinstance(fs, (int, float)) or not fs > 0:
        raise BaselineError("out_of_range_parameter", f"fs={fs} phải > 0")
    snr = meta.get("snr_db")
    if snr is None or not (SNR_VALID_RANGE_DB[0] <= float(snr) <= SNR_VALID_RANGE_DB[1]):
        raise BaselineError("out_of_range_parameter", f"snr_db={snr} ngoài [-10, 30] dB")
    check_stft_params(meta.get("stft_params", {}))

    x = None
    if check_tensor:
        if not tensor_path.exists():
            raise FileNotFoundError(tensor_path)
        x = load_tensor_csv(tensor_path, float(fs))      # chỉ nhận CSV (t_s, I, Q)
        # --- 2. shape + dtype ---------------------------------------------
        if list(x.shape) != list(meta.get("tensor_shape", [])):
            raise BaselineError("invalid_tensor_shape",
                                f"shape thực {list(x.shape)} != khai báo {meta.get('tensor_shape')}")
        if str(x.dtype) != str(meta.get("dtype")):
            raise BaselineError("invalid_tensor_shape",
                                f"dtype thực {x.dtype} != khai báo {meta.get('dtype')}")
        # --- 3. NaN / Inf ---------------------------------------------------
        if not np.all(np.isfinite(x)):
            raise BaselineError("corrupted_data_nan", "tensor chứa NaN/Inf")
    return meta, x
