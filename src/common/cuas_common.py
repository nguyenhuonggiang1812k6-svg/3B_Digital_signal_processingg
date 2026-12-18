"""
cuas_common.py — Thư viện dùng chung cho generator / algorithm / evaluator.

Mọi quy ước ở đây bám theo Baseline v1.0 (Baseline.xlsx, 3 nhóm thống nhất):
  - STFT: Hann, nperseg=128, noverlap=96 (75 %), hop=32, nfft=256
  - Gói dữ liệu: data/baseline/<sample_id>.csv  (tín hiệu: 3 cột t_s, I, Q — đầu vào chính, đưa thẳng vào
                                                 thuật toán được, kể cả file CSV của nhóm khác)
                 data/baseline/<sample_id>.json (metadata kiểu Baseline — TÙY CHỌN, mặc định không sinh;
                                                 có thì dùng thêm để kiểm tra)
                 data/tests/<sample_id>_gt.json (nhãn thật + SNR, góc, ...; chỉ evaluator đọc)
  - Bộ advanced (vd data/advanced/hard_100pts/eval/): mỗi mẫu 1 file <sample_id>.npy (complex64 [1, N] = I + jQ),
                 fs ghi ở manifest.json cùng thư mục (không có thì 10 kHz, hoặc chỉ định bằng --fs)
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
# fs của dữ liệu nhóm 3B: 10 kHz (đổi ngày 2026-12-09; Baseline.xlsx v1.0 dòng 4 ghi 100 kHz).
# Chỉ dùng làm giá trị mặc định: fs thật của mỗi mẫu luôn đo từ cột t_s, fs lúc dò T0 ghi ở
# configs/stft_hanning_128.json › detector.T0_fs_hz.
DATA_FS_HZ = 10_000.0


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


def read_iq_csv(path):
    """
    Đọc CSV (t_s, I, Q) → (x, fs_csv): tensor complex64 shape [1, N] = I + jQ và fs đo từ cột t_s.
    Lỗi định dạng được đổi sang mã lỗi Baseline:
      không phải .csv, sai dòng tiêu đề, cả file ≠ 3 cột, < 128 dòng → invalid_tensor_shape
      một dòng thiếu/thừa ô, ô trống, chữ, NaN, Inf                  → corrupted_data_nan
      t_s không tăng                                                 → out_of_range_parameter
    fs_csv = (N-1) / (t_cuối - t_đầu): tính trên cả bản ghi nên không bị ảnh hưởng bởi việc t_s
    chỉ ghi 6 chữ số thập phân (quan trọng khi fs không chia hết 1 MHz, vd 44.1 kHz).
    """
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise BaselineError("invalid_tensor_shape",
                            f"chỉ nhận file .csv (3 cột t_s, I, Q), nhận được '{path.name}'")
    with open(path, "r", encoding="utf-8-sig") as f:          # -sig: chịu được BOM của Excel
        header = [h.strip() for h in f.readline().strip().split(",")]
    if [h.lower() for h in header] != [c.lower() for c in CSV_COLUMNS]:
        raise BaselineError("invalid_tensor_shape", f"dòng tiêu đề CSV phải là t_s,I,Q, nhận được {header}")
    try:
        d = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2, encoding="utf-8-sig")
    except ValueError as e:
        raise BaselineError("corrupted_data_nan", f"CSV có ô trống hoặc giá trị không phải số ({e})")
    n_min = BASELINE_STFT["nperseg"]
    if d.shape[1] != 3 or d.shape[0] < n_min:
        raise BaselineError("invalid_tensor_shape",
                            f"CSV phải có 3 cột và ≥ {n_min} dòng (1 cửa sổ STFT), nhận được {d.shape}")
    if not np.all(np.isfinite(d)):
        raise BaselineError("corrupted_data_nan", "CSV chứa NaN/Inf")
    span = d[-1, 0] - d[0, 0]
    if not span > 0:
        raise BaselineError("out_of_range_parameter", "cột t_s không tăng theo thời gian")
    fs_csv = (d.shape[0] - 1) / span
    x = (d[:, 1] + 1j * d[:, 2]).astype(np.complex64)[None, :]
    return x, float(fs_csv)


def load_tensor_csv(path, fs: float | None = None) -> np.ndarray:
    """Đọc CSV → tensor [1, N]; nếu cho fs (từ metadata) thì kiểm tra bước t_s khớp fs (±1 %)."""
    x, fs_csv = read_iq_csv(path)
    if fs is not None and abs(fs_csv - fs) > 0.01 * fs:
        raise BaselineError("out_of_range_parameter",
                            f"bước thời gian trong CSV ứng với fs = {fs_csv:.0f} Hz, metadata ghi {fs:.0f} Hz")
    return x


# ---------------------------------------------------------------------------
# Tín hiệu dạng numpy (.npy): tensor complex64 [1, N] = I + jQ, fs nằm ở manifest.json cùng thư mục
# ---------------------------------------------------------------------------
MANIFEST_NAME = "manifest.json"


def read_iq_npy(path) -> np.ndarray:
    """
    Đọc 1 file .npy → tensor complex64 shape [1, N]. Nhận [1, N] hoặc [N], kiểu số phức (complex128 được ép
    về complex64). Mở bằng allow_pickle=False nên file chứa object/pickle (kể cả của nhóm khác) bị từ chối
    mà không chạy code nào trong file. Lỗi → mã Baseline:
      không đọc được như .npy, object/pickle, không phải số phức, shape khác [1, N]/[N], N < 128 → invalid_tensor_shape
      NaN, Inf                                                                                  → corrupted_data_nan
    """
    path = Path(path)
    try:
        a = np.load(path, allow_pickle=False)
    except FileNotFoundError:                            # thiếu tệp (exit 2), không phải lỗi định dạng
        raise
    except (ValueError, OSError, EOFError) as e:
        raise BaselineError("invalid_tensor_shape", f"'{path.name}' không đọc được như mảng numpy .npy ({e})")
    if not np.iscomplexobj(a):
        raise BaselineError("invalid_tensor_shape",
                            f"'{path.name}' kiểu {a.dtype}: phải là số phức I + jQ (complex64), không phải số thực")
    if a.ndim == 1:
        a = a[None, :]
    n_min = BASELINE_STFT["nperseg"]
    if a.ndim != 2 or a.shape[0] != 1 or a.shape[1] < n_min:
        raise BaselineError("invalid_tensor_shape",
                            f"'{path.name}' shape {list(a.shape)}: phải là [1, N] hoặc [N] với N ≥ {n_min} (1 cửa sổ STFT)")
    if not np.all(np.isfinite(a)):
        raise BaselineError("corrupted_data_nan", f"'{path.name}' chứa NaN/Inf")
    return a.astype(np.complex64, copy=False)


def manifest_fs(folder) -> float | None:
    """fs_hz ghi trong <folder>/manifest.json; không có file hoặc không có khóa fs_hz → None.
    fs_hz không phải số > 0 → out_of_range_parameter."""
    p = Path(folder) / MANIFEST_NAME
    if not p.exists():
        return None
    man = load_json(p)
    if "fs_hz" not in man:
        return None
    fs = man["fs_hz"]
    if isinstance(fs, bool) or not isinstance(fs, (int, float)) or not fs > 0:
        raise BaselineError("out_of_range_parameter", f"{p}: fs_hz = {fs!r} phải là số > 0")
    return float(fs)


FS_DEFAULT_SOURCE = "mặc định 10 kHz"
FS_DEFAULT_HINT = ("file .npy không kèm fs (không có --fs, manifest.json không ghi fs_hz) → coi fs = 10 kHz; "
                   "dữ liệu 100 kHz theo Baseline.xlsx thì chạy lại với --fs 100000")


def npy_fs(folder, fs=None) -> tuple[float, str]:
    """fs của các file .npy trong folder và nguồn của nó: fs (--fs) → fs_hz trong manifest.json → 10 kHz
    (nguồn = FS_DEFAULT_SOURCE: .npy không kèm fs, CLI in FS_DEFAULT_HINT)."""
    if fs is not None:
        return float(fs), "--fs"
    fs_man = manifest_fs(folder)
    if fs_man is not None:
        return fs_man, MANIFEST_NAME
    return DATA_FS_HZ, FS_DEFAULT_SOURCE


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
      t   : tâm mỗi khung [s], bước hop/fs (= 3.2 ms ở fs = 10 kHz)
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
        _check_gt(gt_path, sid)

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


def _check_gt(gt_path, sid):
    gt_path = Path(gt_path)
    if not gt_path.exists():
        raise BaselineError("mismatch_id", f"thiếu ground truth {gt_path}")
    gt = load_json(gt_path)
    if gt.get("sample_id") != sid or gt_path.name != f"{sid}_gt.json":
        raise BaselineError("mismatch_id", f"ground truth '{gt_path.name}' không khớp '{sid}'")
    snr = gt.get("snr_db")                     # SNR nằm trong file nhãn thật (điều kiện 4 của Baseline)
    if snr is not None and not (SNR_VALID_RANGE_DB[0] <= float(snr) <= SNR_VALID_RANGE_DB[1]):
        raise BaselineError("out_of_range_parameter", f"snr_db={snr} (nhãn thật) ngoài [-10, 30] dB")


def load_sample(input_path, gt_path=None, fs=None):
    """
    Đọc 1 mẫu cho thuật toán. Nhận 3 kiểu đầu vào:

      <id>.csv  (bộ baseline) : đưa thẳng file tín hiệu 3 cột t_s, I, Q — kể cả file của nhóm khác.
                 sample_id = tên file, fs = đo từ cột t_s.
                 Nếu cạnh nó có <id>.json thì đọc thêm để kiểm tra như Baseline (fs, SNR, STFT, shape).
      <id>.npy  (bộ advanced) : tensor complex64 [1, N] (hoặc [N]) = I + jQ. sample_id = tên file,
                 fs = tham số fs (--fs) → fs_hz trong manifest.json cùng thư mục → 10 kHz (DATA_FS_HZ).
      <id>.json (đúng lệnh Baseline --input <json>) : metadata, tín hiệu là file .csv nằm cạnh.

    fs: với .npy là fs của tín hiệu; với .csv / .json chỉ dùng để kiểm tra fs của file khớp (±1 %).
    Trả về (meta, x): meta luôn có 'sample_id', 'fs' (Hz), 'snr_db' (None nếu không có .json).
    """
    if fs is not None and not fs > 0:
        raise BaselineError("out_of_range_parameter", f"fs = {fs} phải > 0")
    p = Path(input_path)
    suffix = p.suffix.lower()
    if suffix == ".npy":
        return _load_npy_sample(p, gt_path, fs)
    if suffix == ".json":
        meta, x = validate_sample(p, gt_path, check_tensor=True)
    elif suffix == ".csv":
        meta, x = _load_csv_sample(p, gt_path)
    else:
        raise BaselineError("invalid_tensor_shape",
                            f"--input phải là file .csv (t_s, I, Q), .npy (complex64 [1, N]) hoặc .json, "
                            f"nhận được '{p.name}'")
    if fs is not None and abs(float(meta["fs"]) - fs) > 0.01 * fs:
        raise BaselineError("out_of_range_parameter",
                            f"{p.name}: fs của file = {float(meta['fs']):.0f} Hz, --fs = {fs:.0f} Hz")
    return meta, x


def _load_npy_sample(p: Path, gt_path, fs):
    if not p.exists():
        raise FileNotFoundError(p)
    sid = p.stem
    if gt_path is not None:
        _check_gt(gt_path, sid)
    x = read_iq_npy(p)
    fs_used, src = npy_fs(p.parent, fs)
    meta = {"sample_id": sid, "fs": fs_used, "snr_db": None, "input": f"npy (fs từ {src})", "fs_source": src}
    return meta, x


def _load_csv_sample(p: Path, gt_path):
    if not p.exists():
        raise FileNotFoundError(p)
    side = p.with_suffix(".json")
    if side.exists():                                   # có metadata đi kèm → kiểm tra đủ 4 điều kiện
        meta = load_json(side)
        target = resolve_tensor_path(side, meta.get("tensor_file", ""))
        if target.resolve() != p.resolve():
            raise BaselineError("mismatch_id", f"{side.name} trỏ tới '{meta.get('tensor_file')}', không phải {p.name}")
        return validate_sample(side, gt_path, check_tensor=True)
    sid = p.stem                                        # chỉ có CSV → kiểm tra những gì CSV có
    if gt_path is not None:
        _check_gt(gt_path, sid)
    x, fs = read_iq_csv(p)
    meta = {"sample_id": sid, "fs": fs, "snr_db": None, "input": "csv (không có .json đi kèm)"}
    return meta, x


def list_signal_files(folder):
    """Các file tín hiệu trong 1 thư mục: .npy và .csv (bỏ bảng tóm tắt danh_sach_mau_*.csv), sắp theo tên.
    manifest.json, README.md, ... không phải tín hiệu nên không được liệt kê."""
    folder = Path(folder)
    files = list(folder.glob("*.npy")) + [q for q in folder.glob("*.csv") if not q.name.startswith("danh_sach_mau_")]
    return sorted(files, key=lambda q: q.name)


def signal_path_for(data_dir, sid) -> Path:
    """File tín hiệu của mẫu sid trong data_dir: <sid>.npy nếu có, không thì <sid>.csv.
    Không có cả hai → FileNotFoundError."""
    for ext in (".npy", ".csv"):
        q = Path(data_dir) / f"{sid}{ext}"
        if q.exists():
            return q
    raise FileNotFoundError(f"không có {sid}.npy hoặc {sid}.csv trong {data_dir}")

