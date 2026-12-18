"""
plot_compare_baseline.py — So sánh bộ advanced hard_100pts với bộ baseline (cùng thuật toán 3B, T0 = 2246.1 Hz).

    python src/data_generator/advanced/plot_compare_baseline.py

Đọc dự đoán đã có (run_batch.py) + nhãn thật, ghi:
    artifacts/advanced/hard_100pts/fig_so_sanh_voi_baseline.png   B đo được theo SNR, 2 bộ cạnh nhau
    artifacts/advanced/hard_100pts/bang_ket_qua_tung_mau.csv      từng mẫu hard_100pts: nhãn, SNR, B, dự đoán
                                                                  (T0 gốc và T0 dò lại), f_rot thật / ước lượng
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.cuas_common import REPO_ROOT, load_json  # noqa: E402

ADV = REPO_ROOT / "artifacts" / "advanced" / "hard_100pts"


def load_set(pred_dir, gt_dir):
    rows = []
    for g in sorted(Path(gt_dir).glob("STR_*_gt.json")):
        gt = load_json(g)
        p = load_json(Path(pred_dir) / f"{gt['sample_id']}.json")
        rows.append((gt, p))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-pred", default=str(REPO_ROOT / "artifacts" / "predictions"))
    ap.add_argument("--base-gt", default=str(REPO_ROOT / "data" / "tests"))
    ap.add_argument("--adv-pred", default=str(ADV / "predictions"))
    ap.add_argument("--adv-pred-retuned", default=str(ADV / "predictions_T0_retuned"))
    ap.add_argument("--adv-gt", default=str(REPO_ROOT / "data" / "advanced" / "hard_100pts" / "tests"))
    ap.add_argument("--out-dir", default=str(ADV))
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sets = [("Baseline (drone 9 điểm, chim 5–9 điểm)", load_set(a.base_pred, a.base_gt)),
            ("Advanced hard_100pts (100 điểm)", load_set(a.adv_pred, a.adv_gt))]
    T0 = sets[1][1][0][1]["threshold_T0_hz"]

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for axi, (name, rows) in zip(ax, sets):
        ok = 0
        for gt, p in rows:
            col = "tab:red" if gt["class"] == "uav" else "tab:green"
            good = p["predicted_class"] == gt["class"]
            ok += good
            axi.scatter(gt["snr_db"], p["micro_doppler_bandwidth_hz"], s=60, lw=1.8,
                        c=col if good else "none", edgecolors=col)
        axi.axhline(T0, color="k", ls="--", lw=1)
        axi.text(-5, T0 + 120, f"T0 = {T0:.0f} Hz", fontsize=9)
        axi.set(title=f"{name}: đúng {ok}/{len(rows)}", xlabel="SNR [dB]")
        axi.grid(alpha=.3)
    ax[0].set_ylabel("B đo được [Hz]")
    ax[0].scatter([], [], c="tab:red", label="drone")
    ax[0].scatter([], [], c="tab:green", label="chim")
    ax[0].scatter([], [], c="none", edgecolors="k", label="rỗng = đoán sai")
    ax[0].legend(fontsize=9, loc="upper left")
    fig.suptitle(f"Thuật toán 3B giữ nguyên: bộ eval baseline ({len(sets[0][1])} mẫu) "
                 f"và hard_100pts ({len(sets[1][1])} mẫu)")
    fig.tight_layout()
    fig.savefig(out / "fig_so_sanh_voi_baseline.png", dpi=130)
    plt.close(fig)

    retuned = {}
    if Path(a.adv_pred_retuned).is_dir():
        for gt, p in load_set(a.adv_pred_retuned, a.adv_gt):
            retuned[gt["sample_id"]] = p
    T0r = next(iter(retuned.values()))["threshold_T0_hz"] if retuned else None
    cols = ["sample_id", "lop_that", "snr_db", "B_hz", f"du_doan_T0_{T0:.0f}",
            f"du_doan_T0_{T0r:.0f}" if T0r else "du_doan_T0_do_lai", "rotor_freq_that", "rotor_freq_uoc_luong"]
    with open(out / "bang_ket_qua_tung_mau.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for gt, p in sets[1][1]:
            pr = retuned.get(gt["sample_id"], {})
            w.writerow([gt["sample_id"], gt["class"], gt["snr_db"], p["micro_doppler_bandwidth_hz"],
                        p["predicted_class"], pr.get("predicted_class", ""),
                        "" if gt["rotor_freq"] is None else round(gt["rotor_freq"], 2),
                        p.get("estimated_rotor_freq_hz") or ""])
    print(f"Đã lưu {out / 'fig_so_sanh_voi_baseline.png'} và {out / 'bang_ket_qua_tung_mau.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
