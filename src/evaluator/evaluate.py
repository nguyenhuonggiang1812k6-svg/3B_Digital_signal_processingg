"""
evaluate.py — Trình đánh giá tự động (sheet Evaluator_Metrics của Baseline v1.0).

    python src/evaluator/evaluate.py --pred-dir artifacts/predictions --gt-dir data/tests \
                                     --data-dir data/baseline --out-dir artifacts/evaluation

Đầu ra:
  results.csv         3 cột: filename, label_goc, label_du_doan   (yêu cầu dòng 26 Baseline)
  metrics.json        Acc, P/R/F1 từng lớp, CM 3×3, MAE/RMSE rotor_freq, Time_avg, lỗi validator
  confusion_matrix.png, accuracy_vs_snr.png
  evaluator.log       các mẫu bị loại (mismatch_id, invalid_tensor_shape, corrupted_data_nan,
                      out_of_range_parameter)
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import CLASSES, REPO_ROOT, BaselineError, load_json, load_sample, save_json  # noqa: E402


def confusion(y_true, y_pred, labels=CLASSES):
    cm = np.zeros((len(labels), len(labels)), dtype=int)       # hàng = thật, cột = dự đoán
    for a, b in zip(y_true, y_pred):
        cm[labels.index(a), labels.index(b)] += 1
    return cm


def prf(cm, i):
    tp = cm[i, i]
    p = tp / cm[:, i].sum() if cm[:, i].sum() else None        # Precision
    r = tp / cm[i, :].sum() if cm[i, :].sum() else None        # Recall
    f1 = 2 * p * r / (p + r) if p is not None and r is not None and (p + r) > 0 else None
    return p, r, f1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default=str(REPO_ROOT / "artifacts" / "predictions"))
    ap.add_argument("--gt-dir", default=str(REPO_ROOT / "data" / "tests"))
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "baseline"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "evaluation"))
    a = ap.parse_args(argv)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    rows, log, mae_err, times, snrs = [], [], [], [], []
    for gt_path in sorted(Path(a.gt_dir).glob("STR_*_gt.json")):
        sid = gt_path.name[:-len("_gt.json")]
        sig_path = Path(a.data_dir) / f"{sid}.csv"            # file tín hiệu (json cùng tên: tùy chọn)
        pred_path = Path(a.pred_dir) / f"{sid}.json"
        try:
            meta, _ = load_sample(sig_path, gt_path)
            if not pred_path.exists():
                raise BaselineError("mismatch_id", f"không có dự đoán cho {sid}")
            pred = load_json(pred_path)
            if pred.get("sample_id") != sid:
                raise BaselineError("mismatch_id", f"sample_id dự đoán {pred.get('sample_id')} != {sid}")
            if pred.get("predicted_class") not in CLASSES:
                raise BaselineError("out_of_range_parameter", f"predicted_class={pred.get('predicted_class')}")
        except (BaselineError, FileNotFoundError) as e:
            code = getattr(e, "code", "missing_file")
            log.append(f"{sid}\t{code}\t{e}")
            continue
        gt = load_json(gt_path)
        rows.append((f"{sid}.csv", gt["class"], pred["predicted_class"]))
        snr = gt.get("snr_db", meta.get("snr_db"))         # SNR nằm trong nhãn thật (hoặc .json nếu có)
        snrs.append(np.nan if snr is None else snr)
        times.append(pred.get("processing_time_ms", np.nan))
        if gt["class"] == "uav" and gt.get("rotor_freq") is not None \
                and pred.get("estimated_rotor_freq_hz") is not None:
            mae_err.append(pred["estimated_rotor_freq_hz"] - gt["rotor_freq"])

    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "label_goc", "label_du_doan"])
        w.writerows(rows)
    (out / "evaluator.log").write_text("\n".join(log) + ("\n" if log else ""), encoding="utf-8")
    if not rows:
        print("Không có mẫu hợp lệ."); return 1

    yt, yp = [r[1] for r in rows], [r[2] for r in rows]
    cm = confusion(yt, yp)
    per_class = {}
    for i, c in enumerate(CLASSES):
        p, r, f1 = prf(cm, i)
        per_class[c] = {"precision": p, "recall": r, "f1": f1, "support": int(cm[i].sum())}
    err = np.array(mae_err)
    metrics = {
        "n_valid": len(rows), "n_rejected": len(log),
        "accuracy_pct": 100.0 * np.trace(cm) / cm.sum(),
        "per_class": per_class,
        "confusion_matrix": {"labels": list(CLASSES), "rows_true_cols_pred": cm.tolist()},
        "rotor_freq_MAE_hz": float(np.mean(np.abs(err))) if err.size else None,
        "rotor_freq_RMSE_hz": float(np.sqrt(np.mean(err ** 2))) if err.size else None,
        "rotor_freq_n": int(err.size),
        "time_avg_ms": float(np.nanmean(times)),
    }
    save_json(metrics, out / "metrics.json")

    # --- Hình: confusion matrix -------------------------------------------
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES)
    ax.set(xlabel="Dự đoán", ylabel="Thực tế", title=f"Confusion matrix — Acc {metrics['accuracy_pct']:.1f} %")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150); plt.close(fig)

    # --- Hình: accuracy theo SNR ---------------------------------------------
    s = np.array(snrs, dtype=float); ok = np.array([a_ == b_ for a_, b_ in zip(yt, yp)])
    cls = np.array(yt)
    has_snr = np.isfinite(s).any()
    edges = (np.arange(5 * np.floor(np.nanmin(s) / 5), 5 * np.floor(np.nanmax(s) / 5) + 10, 5)
             if has_snr else np.array([]))                      # bước 5 dB, phủ hết SNR có trong dữ liệu
    fig, ax = plt.subplots(figsize=(6, 3.8))
    if not has_snr:
        ax.text(0.5, 0.5, "Không có SNR (nhãn thật không ghi snr_db)", ha="center", va="center",
                transform=ax.transAxes)
    for c, col in (("uav", "tab:red"), ("bird", "tab:green"), (None, "k")):
        acc, ctr = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (s >= lo) & (s < hi) & ((cls == c) if c else True)
            if m.any():
                acc.append(100 * ok[m].mean()); ctr.append((lo + hi) / 2)
        if ctr:
            ax.plot(ctr, acc, "o-", color=col, label=c or "tổng")
    ax.set(xlabel="SNR [dB]", ylabel="Accuracy / Recall [%]", ylim=(0, 105),
           title="Độ chính xác theo SNR (tập đánh giá)")
    ax.grid(alpha=.3)
    if has_snr:
        ax.legend()
    fig.tight_layout(); fig.savefig(out / "accuracy_vs_snr.png", dpi=150); plt.close(fig)

    print(f"Accuracy = {metrics['accuracy_pct']:.1f} %  ({len(rows)} mẫu hợp lệ, {len(log)} bị loại)")
    for c in ("uav", "bird"):
        pc = per_class[c]
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
        print(f"  {c:5s} P={fmt(pc['precision'])} R={fmt(pc['recall'])} F1={fmt(pc['f1'])}")
    print(f"  rotor_freq MAE={metrics['rotor_freq_MAE_hz']} Hz RMSE={metrics['rotor_freq_RMSE_hz']} Hz "
          f"(n={err.size})   Time_avg={metrics['time_avg_ms']:.1f} ms")
    print("  CM (hàng=thật, cột=dự đoán, thứ tự uav/bird/clutter):\n", cm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
