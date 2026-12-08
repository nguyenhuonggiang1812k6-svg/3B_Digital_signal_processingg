"""
run_detection.py — CLI chuẩn Baseline v1.0 (sheet Interface_Va_CLI).

    python src/algorithm/run_detection.py --input <input_json> --config <config_json> --output <output_json>

  --input  : metadata JSON của mẫu (data/baseline/<sample_id>.json), chứa link tới file tín hiệu .csv
             (3 cột t_s, I, Q; file .csv phải nằm cùng thư mục với .json hoặc theo đường dẫn từ gốc repo)
  --config : cấu hình thuật toán (configs/stft_hanning_128.json)
  --output : JSON kết quả (lưu trong artifacts/)

Exit code: 0 = thành công; 2 = thiếu tệp; 3 = sai định dạng / tham số (mã lỗi Baseline in ra stderr).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import BaselineError, check_stft_params, load_json, save_json, validate_sample  # noqa: E402
from algorithm.cuas_detector import detect  # noqa: E402

EXIT_OK, EXIT_MISSING, EXIT_FORMAT = 0, 2, 3


def run_one(meta_path, cfg, out_path=None):
    """Đọc + kiểm tra mẫu, chạy detect, trả về dict theo chuẩn đầu ra JSON."""
    meta, x = validate_sample(meta_path, gt_path=None, check_tensor=True)
    t0 = time.perf_counter()
    r = detect(x, float(meta["fs"]), cfg)
    dt_ms = (time.perf_counter() - t0) * 1e3
    if r["predicted_class"] is None:
        raise BaselineError("out_of_range_parameter",
                            "detector.T0_hz = null — chạy src/algorithm/calibrate_threshold.py trước")
    out = {
        "sample_id": meta["sample_id"],
        "predicted_class": r["predicted_class"],
        "confidence_score": round(r["confidence_score"], 4),
        "estimated_doppler_shift_hz": round(r["f_body_hz"], 2),
        "estimated_rotor_freq_hz": None if r["rotor_freq_hz"] is None else round(r["rotor_freq_hz"], 2),
        "processing_time_ms": round(dt_ms, 2),
        # trường phụ (ngoài chuẩn, phục vụ phân tích)
        "micro_doppler_bandwidth_hz": round(r["bandwidth_hz"], 1),
        "threshold_T0_hz": cfg["detector"]["T0_hz"],
    }
    if out_path:
        save_json(out, out_path)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="C-UAS micro-Doppler detector (Baseline v1.0)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    try:
        cfg = load_json(a.config)
        check_stft_params(cfg["stft"])
        out = run_one(a.input, cfg, a.output)
    except FileNotFoundError as e:
        print(f"[missing_file] {e}", file=sys.stderr)
        return EXIT_MISSING
    except BaselineError as e:
        print(str(e), file=sys.stderr)
        return EXIT_FORMAT
    except (KeyError, ValueError) as e:
        print(f"[invalid_format] {e}", file=sys.stderr)
        return EXIT_FORMAT
    print(f"{out['sample_id']}: {out['predicted_class']} (conf={out['confidence_score']}, "
          f"B={out['micro_doppler_bandwidth_hz']} Hz, f_D={out['estimated_doppler_shift_hz']} Hz, "
          f"f_rot={out['estimated_rotor_freq_hz']} Hz, {out['processing_time_ms']} ms)")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
