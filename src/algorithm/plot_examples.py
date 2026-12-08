"""
plot_examples.py — Hình minh họa từng bước pipeline cho 1 mẫu UAV và 1 mẫu chim.

    python src/algorithm/plot_examples.py            # tự chọn mẫu SNR cao nhất mỗi lớp
    python src/algorithm/plot_examples.py --uav STR_20261208_019 --bird STR_20261208_010

Kết quả: artifacts/figures/fig_pipeline_examples.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import REPO_ROOT, load_json, load_sample, to_db  # noqa: E402
from algorithm.cuas_detector import detect  # noqa: E402


def pick(cls, data_dir, gt_dir):
    best = None
    for g in sorted(Path(gt_dir).glob("STR_*_gt.json")):
        gt = load_json(g)
        if gt["class"] != cls:
            continue
        side = Path(data_dir) / f"{gt['sample_id']}.json"            # SNR lấy từ .json nếu có
        snr = load_json(side).get("snr_db", -np.inf) if side.exists() else -np.inf
        if best is None or snr > best[1]:
            best = (gt["sample_id"], snr)
    return best[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "baseline"))
    ap.add_argument("--gt-dir", default=str(REPO_ROOT / "data" / "tests"))
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "stft_hanning_128.json"))
    ap.add_argument("--uav"); ap.add_argument("--bird")
    ap.add_argument("--out", default=str(REPO_ROOT / "artifacts" / "figures" / "fig_pipeline_examples.png"))
    a = ap.parse_args(argv)
    cfg = load_json(a.config)
    T0 = cfg["detector"]["T0_hz"]
    sids = {"uav": a.uav or pick("uav", a.data_dir, a.gt_dir),
            "bird": a.bird or pick("bird", a.data_dir, a.gt_dir)}

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for row, cls in enumerate(("uav", "bird")):
        sid = sids[cls]
        meta, x = load_sample(Path(a.data_dir) / f"{sid}.csv")
        gt = load_json(Path(a.gt_dir) / f"{sid}_gt.json")
        r = detect(x, meta["fs"], cfg, keep_maps=True)
        f, t = r["f"] / 1e3, r["t"]
        # (a) spectrogram thô
        P = to_db(np.abs(r["S_raw"]) ** 2); vmax = P.max()
        im = ax[row, 0].pcolormesh(t, f, P, vmin=vmax - 60, vmax=vmax, shading="auto", cmap="jet")
        ax[row, 0].set(ylim=(-6, 6), xlabel="t [s]", ylabel="Doppler [kHz]",
                       title=f"{cls.upper()} {sid} — STFT thô"
                             + ("" if meta.get("snr_db") is None else f" (SNR {meta['snr_db']:.1f} dB)"))
        fig.colorbar(im, ax=ax[row, 0], label="dB")
        # (b) micro-Doppler (thân đã về 0 Hz và bị khử), zoom 80 ms
        Pm = to_db(np.abs(r["S_md"]) ** 2); vmax = Pm.max()
        im = ax[row, 1].pcolormesh(t * 1e3, f, Pm, vmin=vmax - 50, vmax=vmax, shading="auto", cmap="jet")
        ax[row, 1].set(xlim=(0, 80), ylim=(-6, 6), xlabel="t [ms]", ylabel="f − f_body [kHz]",
                       title="Micro-Doppler sau khử thân (zoom 80 ms)")
        fig.colorbar(im, ax=ax[row, 1], label="dB")
        # (c) phổ trung bình + bandwidth
        ax[row, 2].plot(f, to_db(r["P_mean"]), color="k", lw=1)
        thr = r["noise_floor"] * 10 ** (cfg["detector"]["bw_threshold_db"] / 10)
        ax[row, 2].axhline(to_db(thr), color="tab:orange", ls="--", label="sàn nhiễu + 3 dB")
        if r["f_lo_hz"] is not None:
            ax[row, 2].axvspan(r["f_lo_hz"] / 1e3, r["f_hi_hz"] / 1e3, color="tab:blue", alpha=.15,
                               label=f"B = {r['bandwidth_hz']:.0f} Hz")
        ax[row, 2].set(xlim=(-8, 8), xlabel="f − f_body [kHz]", ylabel="P̄(f) [dB]",
                       title=f"Phổ TB → B vs T0={T0:.0f} Hz → '{r['predicted_class']}'")
        ax[row, 2].legend(fontsize=8); ax[row, 2].grid(alpha=.3)
        print(f"{cls}: {sid} B={r['bandwidth_hz']:.0f} Hz pred={r['predicted_class']} "
              f"f_body={r['f_body_hz']:.1f} (true {gt['true_body_doppler_hz']}) "
              f"f_rot={r['rotor_freq_hz']} (true {gt['rotor_freq']})")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    return 0


if __name__ == "__main__":
    sys.exit(main())
