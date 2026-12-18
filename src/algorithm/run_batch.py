"""
run_batch.py — Chạy run_detection cho mọi file tín hiệu (.csv và .npy) trong 1 thư mục.

    python src/algorithm/run_batch.py --data-dir data/baseline --config configs/stft_hanning_128.json \
                                      --out-dir artifacts/predictions
    python src/algorithm/run_batch.py --data-dir data/advanced/hard_100pts/eval \
                                      --out-dir artifacts/advanced/hard_100pts/predictions

Mỗi file .csv (3 cột t_s, I, Q) hoặc .npy (complex64 [1, N]) là 1 mẫu; file .json cùng tên với file CSV nếu có
thì dùng thêm để kiểm tra; manifest.json, README.md, danh_sach_mau_*.csv không phải mẫu nên bị bỏ qua.
fs của file .npy: --fs → fs_hz trong <data-dir>/manifest.json → 10 kHz.
Muốn chạy mẫu của nhóm khác: chép các file của họ vào 1 thư mục rồi --data-dir <thư mục đó>
(.npy 100 kHz không kèm manifest.json: thêm --fs 100000).
Mẫu lỗi (mismatch_id, invalid_tensor_shape, ...) được ghi vào <out-dir>/errors.log và bỏ qua.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import (FS_DEFAULT_HINT, FS_DEFAULT_SOURCE, BaselineError, REPO_ROOT,  # noqa: E402
                                check_stft_params, list_signal_files, load_json, npy_fs)
from algorithm.run_detection import run_one  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "baseline"))
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "stft_hanning_128.json"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "predictions"))
    ap.add_argument("--fs", type=float, default=None,
                    help="fs [Hz] của các file .npy (mặc định: manifest.json trong --data-dir, không có thì 10 kHz)")
    a = ap.parse_args(argv)
    cfg = load_json(a.config)
    check_stft_params(cfg["stft"])
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metas = list_signal_files(a.data_dir)
    if any(m.suffix.lower() == ".npy" for m in metas):
        try:
            if npy_fs(a.data_dir, a.fs)[1] == FS_DEFAULT_SOURCE:
                print(f"[lưu ý] {a.data_dir}: {FS_DEFAULT_HINT}", file=sys.stderr)     # nhắc 1 lần cho cả thư mục
        except BaselineError:
            pass                                    # manifest.json hỏng: từng mẫu sẽ báo lỗi riêng ở dưới
    errs = []
    for m in metas:
        try:
            o = run_one(m, cfg, out_dir / f"{m.stem}.json", fs=a.fs, fs_notice=False)
            print(f"{o['sample_id']}  {o['predicted_class']:4s}  B={o['micro_doppler_bandwidth_hz']:8.1f} Hz")
        except (BaselineError, FileNotFoundError, KeyError, ValueError) as e:
            errs.append(f"{m.name}: {e}")
            print(f"SKIP {m.name}: {e}", file=sys.stderr)
    (out_dir / "errors.log").write_text("\n".join(errs) + ("\n" if errs else ""), encoding="utf-8")
    print(f"Done: {len(metas) - len(errs)} OK, {len(errs)} lỗi")
    return 0


if __name__ == "__main__":
    sys.exit(main())
