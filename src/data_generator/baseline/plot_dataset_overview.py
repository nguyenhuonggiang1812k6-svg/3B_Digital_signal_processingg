"""
plot_dataset_overview.py — Hình tổng quan cả bộ dữ liệu: 1 ô spectrogram nhỏ cho mỗi mẫu.

    python src/data_generator/baseline/plot_dataset_overview.py
    → artifacts/figures/fig_dataset_overview.png

Mỗi ô = STFT Baseline (Hann 128/96/256) của 1 file CSV, trục ngang 0–1 s, trục dọc Doppler ±6 kHz,
màu = công suất (dB, 50 dB dưới đỉnh của chính ô đó). Drone xếp trước (các hàng trên, viền đỏ),
chim xếp sau (các hàng dưới, viền xanh). Tiêu đề ô: số thứ tự mẫu · SNR.
Mặc định 5 ô mỗi hàng (20 mẫu → 4 hàng); bộ lớn hơn thì dùng --ncol 10.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.cuas_common import REPO_ROOT, baseline_stft, load_json, load_sample, to_db  # noqa: E402

F_MAX_HZ = 6000.0      # chỉ vẽ dải Doppler ±6 kHz (micro-Doppler drone ≤ ~4.7 kHz)
FRAMES_PER_PIXEL = 20  # gộp 20 khung STFT (6.4 ms) thành 1 cột ảnh cho nhẹ hình


def tile(sig_path):
    meta, x = load_sample(sig_path)
    f, t, S = baseline_stft(x.reshape(-1), meta["fs"])
    keep = np.abs(f) <= F_MAX_HZ
    P = np.abs(S[keep]) ** 2
    n = P.shape[1] // FRAMES_PER_PIXEL * FRAMES_PER_PIXEL
    P = P[:, :n].reshape(P.shape[0], -1, FRAMES_PER_PIXEL).mean(axis=2)
    return meta, to_db(P), t[n - 1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "baseline"))
    ap.add_argument("--gt-dir", default=str(REPO_ROOT / "data" / "tests"))
    ap.add_argument("--out", default=str(REPO_ROOT / "artifacts" / "figures" / "fig_dataset_overview.png"))
    ap.add_argument("--ncol", type=int, default=5, help="số ô mỗi hàng")
    a = ap.parse_args(argv)

    groups, snr_of = {"uav": [], "bird": []}, {}
    for g in sorted(Path(a.gt_dir).glob("STR_*_gt.json")):
        gt = load_json(g)
        groups.setdefault(gt["class"], []).append(gt["sample_id"])
        snr_of[gt["sample_id"]] = gt.get("snr_db")                    # SNR nằm trong nhãn thật
    ids = groups["uav"] + groups["bird"]
    ncol = a.ncol
    nrow = int(np.ceil(len(ids) / ncol))

    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2.8, nrow * 2.3), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for k, sid in enumerate(ids):
        ax = axes[k // ncol, k % ncol]
        meta, P, t_end = tile(Path(a.data_dir) / f"{sid}.csv")
        vmax = P.max()
        ax.imshow(P, origin="lower", aspect="auto", cmap="jet", vmin=vmax - 50, vmax=vmax,
                  extent=[0, t_end, -F_MAX_HZ / 1e3, F_MAX_HZ / 1e3])
        cls = "uav" if sid in groups["uav"] else "bird"
        color = "tab:red" if cls == "uav" else "tab:green"
        for sp in ax.spines.values():
            sp.set_edgecolor(color); sp.set_linewidth(2.5)
        snr = snr_of.get(sid, meta.get("snr_db"))
        snr_txt = "" if snr is None else f" · {snr:.0f} dB"
        ax.set_title(f"{sid[-3:]}{snr_txt}", fontsize=10, color=color, pad=2)
        ax.tick_params(labelsize=7, length=2, pad=1)
    for k in range(len(ids), nrow * ncol):
        axes[k // ncol, k % ncol].axis("off")
    for r in range(nrow):
        axes[r, 0].set_ylabel("Doppler [kHz]", fontsize=8)
    for c in range(ncol):
        axes[-1, c].set_xlabel("t [s]", fontsize=8)
    n_u, n_b = len(groups["uav"]), len(groups["bird"])
    fig.suptitle(f"Bộ dữ liệu đánh giá: {len(ids)} mẫu CSV — {n_u} drone (viền đỏ, trên) + {n_b} chim "
                 f"(viền xanh, dưới)\nMỗi ô: STFT 1 s, Doppler ±6 kHz, tiêu đề = số mẫu · SNR",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print(f"Đã lưu {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
