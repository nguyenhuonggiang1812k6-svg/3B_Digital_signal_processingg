"""
generate_100pts.py — Generator ADVANCED "hard_100pts": drone và chim đều có đúng 100 điểm phản xạ.

Generator baseline (src/data_generator/baseline/generate_baseline.py) GIỮ NGUYÊN. File này chỉ dùng lại các hàm
hình học / echo / nhiễu của nó và thay mô hình điểm tán xạ. Mọi khoảng tham số (fc, fs, f_rot, chiều dài lá, tổng biên độ
lá/cánh, vỗ cánh 5 Hz / 15–45°, SNR) giữ đúng Baseline v1.0 + phần 3 nhóm chốt; chỉ số điểm (100) vượt dòng 32 (5–9).

  Drone (100 điểm) = 4 điểm thân + 4 rotor × 2 lá × 12 điểm/lá
      thân : 4 điểm tại 4 tâm rotor (động cơ), mỗi điểm a = 1/4 → tổng thân = 1 (như baseline)
      lá   : 12 điểm, điểm k (k = 1..12) ở r_k = L·(k/12)^p, biên độ a_k ∝ (1 − k/12 + 1/12)^q,
             tổng mỗi lá = blade_amp_rel_body = 0.25 (như baseline), điểm cuối luôn ở mũi lá (r = L = 0.12 m)
             p = blade_radius_power, q = blade_amp_taper_power (config). Bộ hard_100pts: p = 2 (dồn điểm về gốc lá),
             q = 2 (gốc lá dày phản xạ mạnh, mũi lá mỏng phản xạ yếu). p = 1, q = 0 → rải đều, biên độ bằng nhau.
  Chim (100 điểm) = 2 điểm thân + 2 cánh × 49 điểm/cánh
      thân : đầu và đuôi, ±0.10 m theo hướng bay, mỗi điểm a = 0.5 → tổng thân = 1
      cánh : 49 điểm rải đều từ gốc tới mũi cánh, mỗi điểm a = 0.6/49 → tổng mỗi cánh = 0.6
             (= chim 5 điểm của baseline: 2 điểm × 0.3)

Vì mũi lá phản xạ yếu, mép micro-Doppler của drone (quyết định bandwidth B) chìm vào nhiễu → B nhỏ → thuật toán
"B > T0 → drone" dễ nhận drone thành chim. Dữ liệu này KHÔNG thay dữ liệu baseline.

Chạy (từ gốc repo; mặc định config = configs/advanced_100pts_hard_generator.json):
    python src/data_generator/advanced/generate_100pts.py --split eval    # data/advanced/hard_100pts/eval + tests
    python src/data_generator/advanced/generate_100pts.py --split train   # data/advanced/hard_100pts/train (không commit)
    python src/data_generator/advanced/generate_100pts.py --split eval --out-dir /tmp/x   # thư mục khác
    ./run_advanced.sh                                                     # sinh + chạy đủ pipeline

Đầu ra (dạng numpy, không qua CSV — đây là bộ đem đi thách đấu các nhóm khác):
    thư mục tín hiệu : <sample_id>.npy (complex64 [1, N] = I + jQ, N = 10 000 = 1 s ở fs = 10 kHz)
                       + manifest.json (fs, fc, dtype, shape, danh sách sample_id — KHÔNG có nhãn)
    thư mục nhãn     : <sample_id>_gt.json + danh_sach_mau_<split>.csv (bảng tóm tắt, CÓ nhãn)
    eval  → tín hiệu ở <out-dir>/eval (phát cho nhóm khác), nhãn ở <out-dir>/tests (nhóm 3B giữ lại để chấm)
    train → cả hai ở <out-dir>/train
Trước khi ghi, xóa file CSV cũ của bộ này (STR_20261216_*.csv) và bảng danh_sach_mau_<split>.csv cũ trong thư mục
tín hiệu (bản CSV trước 2026-12-18 để bảng có nhãn ngay trong eval/).
sample_id STR_20261216_XXX (eval 101–200, train 601–700, đặt bằng start_index_eval / start_index_train trong config)
để không trùng baseline (STR_20261208_XXX). Sinh lại với cùng seed → các file trùng từng byte.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baseline"))
from common.cuas_common import C0, MANIFEST_NAME, REPO_ROOT, load_json, save_json  # noqa: E402
from generate_baseline import add_awgn, draw_geometry, echo_from_points  # noqa: E402

ID_DATE = "20261216"
N_POINTS = 100


def body_track(t, geo):
    return geo["p0"][:, None] + geo["vel"][:, None] * t[None, :]      # [3, N], bay thẳng đều


def blade_layout(M, L, p=1.0, q=0.0):
    """M điểm dọc lá: r_k = L·(k/M)^p (điểm cuối luôn ở mũi lá), trọng số biên độ w_k ∝ (1 − k/M + 1/M)^q.
    Trả về r, w, Σw (biên độ điểm k = tổng_lá · w_k / Σw).
    p = 1, q = 0 → rải đều, biên độ bằng nhau (bản 100 điểm gốc)."""
    k = np.arange(1, M + 1) / M
    r = np.linspace(L / M, L, M) if p == 1 else L * k ** p     # p = 1: đúng từng bit như bản gốc
    w = (1.0 - k + 1.0 / M) ** q
    return r, w, w.sum()


def simulate_uav_100(t, geo, cfg_d, rng, lam):
    fr = rng.uniform(*cfg_d["rotor_freq_hz"])
    Nb = int(cfg_d["n_blades_per_rotor"])
    L, arm = cfg_d["blade_length_m"], cfg_d["arm_length_m"]
    M = int(cfg_d["points_per_blade"])
    n_body = int(cfg_d["n_body_points"])

    body = body_track(t, geo)
    h = geo["h"]
    s_ax = np.array([-h[1], h[0], 0.0])
    hubs = [body + (arm * (np.cos(np.pi / 4 + i * np.pi / 2) * h + np.sin(np.pi / 4 + i * np.pi / 2) * s_ax))[:, None]
            for i in range(4)]                                         # cấu hình X
    if n_body != 4:
        raise ValueError("drone advanced: thân đặt tại 4 động cơ → n_body_points phải = 4")
    pts = [hub[None] for hub in hubs]
    amps = [1.0 / n_body] * n_body
    r, w, w_sum = blade_layout(M, L, cfg_d.get("blade_radius_power", 1.0), cfg_d.get("blade_amp_taper_power", 0.0))
    a_pts = cfg_d["blade_amp_rel_body"] * w / w_sum                    # tổng mỗi lá = blade_amp_rel_body
    spin = [+1, -1, +1, -1]
    for i, hub in enumerate(hubs):
        phi0 = rng.uniform(0, 2 * np.pi)
        for b in range(Nb):
            phi = spin[i] * 2 * np.pi * fr * t + phi0 + 2 * np.pi * b / Nb
            dirv = np.cos(phi)[None, :] * h[:, None] + np.sin(phi)[None, :] * s_ax[:, None]
            for rr, aa in zip(r, a_pts):
                pts.append((hub + rr * dirv)[None])
                amps.append(aa)
    P = np.concatenate(pts, axis=0)
    s = echo_from_points(P, np.asarray(amps), lam)
    truth = dict(num_rotors=4, rotor_freq=float(fr), flapping_freq=None, n_scatter_points=int(P.shape[0]),
                 n_body_points=n_body, points_per_blade=M,
                 blade_radius_power=float(cfg_d.get("blade_radius_power", 1.0)),
                 blade_amp_taper_power=float(cfg_d.get("blade_amp_taper_power", 0.0)),
                 blade_tip_amp=float(a_pts[-1]))
    return s, truth


def simulate_bird_100(t, geo, base_b, cfg_b, rng, lam):
    f_flap = float(base_b["flapping_freq_hz"])
    A = np.deg2rad(rng.uniform(*base_b["flap_amplitude_deg_range"]))
    K = int(cfg_b["points_per_wing"])
    n_body = int(cfg_b["n_body_points"])
    d_body = float(cfg_b["body_point_offset_m"])
    Lw = rng.uniform(*cfg_b["wing_length_m"])
    a_w = cfg_b["wing_amp_total_rel_body"] / K                         # tổng mỗi cánh = wing_amp_total_rel_body

    body = body_track(t, geo)
    h = geo["h"]
    s_ax = np.array([-h[1], h[0], 0.0])
    z = np.array([0.0, 0.0, 1.0])
    if n_body != 2:
        raise ValueError("chim advanced: thân là 2 điểm đầu/đuôi → n_body_points phải = 2")
    pts = [(body + d_body * h[:, None])[None], (body - d_body * h[:, None])[None]]   # đầu, đuôi
    amps = [1.0 / n_body] * n_body
    phi0 = rng.uniform(0, 2 * np.pi)
    theta = A * np.sin(2 * np.pi * f_flap * t + phi0)
    r = np.linspace(Lw / K, Lw, K)
    for side in (+1, -1):
        dirv = side * np.cos(theta)[None, :] * s_ax[:, None] + np.sin(theta)[None, :] * z[:, None]
        for rr in r:
            pts.append((body + rr * dirv)[None])
            amps.append(a_w)
    P = np.concatenate(pts, axis=0)
    s = echo_from_points(P, np.asarray(amps), lam)
    truth = dict(num_rotors=None, rotor_freq=None, flapping_freq=f_flap, n_scatter_points=int(P.shape[0]),
                 n_body_points=n_body, points_per_wing=K,
                 flap_amplitude_deg=float(np.rad2deg(A)), wing_length_m=float(Lw))
    return s, truth


def remove_stale(data_dir: Path, split: str) -> int:
    """Xóa file CSV cũ của bộ này (STR_20261216_*.csv) và bảng danh_sach_mau_<split>.csv trong thư mục tín hiệu.
    Bảng tóm tắt (có nhãn) nay nằm ở thư mục nhãn; ở split train hai thư mục trùng nhau nên bảng được ghi lại ngay sau."""
    stale = sorted(data_dir.glob(f"STR_{ID_DATE}_*.csv"))
    summary = data_dir / f"danh_sach_mau_{split}.csv"
    if summary.exists():
        stale.append(summary)
    for q in stale:
        q.unlink()
    if stale:
        print(f"Đã xóa {len(stale)} file CSV cũ trong {data_dir}")
    return len(stale)


def write_manifest(data_dir: Path, split: str, sample_ids: list, fs: float, fc: float, n: int) -> Path:
    """manifest.json đi kèm các file .npy: những gì .npy không tự chứa (fs, fc, ...). KHÔNG ghi nhãn."""
    man = {
        "dataset": "hard_100pts",
        "team": "3B",
        "split": split,
        "format": "npy",
        "dtype": "complex64",
        "shape": [1, n],
        "fs_hz": fs,
        "fc_hz": fc,
        "duration_s": n / fs,
        "n_samples": len(sample_ids),
        "sample_ids": sample_ids,
        "signal": "I + jQ, biên độ tuyến tính (chuẩn hóa), radar CW",
        "how_to_read": "x = numpy.load('<sample_id>.npy')  # complex64, shape [1, N]",
        "labels": "không có trong thư mục này",
    }
    p = data_dir / MANIFEST_NAME
    save_json(man, p)
    return p


def generate(cfg, split, data_dir: Path, gt_dir: Path, start_index: int):
    base, supp = cfg["from_baseline"], cfg["agreed_supplement"]
    fs, fc = float(base["fs_hz"]), float(base["fc_hz"])
    lam = C0 / fc
    t = np.arange(int(round(supp["duration_s"] * fs))) / fs
    n_per, seed = ((supp["n_samples_per_class_eval"], supp["seed_eval"]) if split == "eval"
                   else (supp["n_samples_per_class_train"], supp["seed_train"]))
    data_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    remove_stale(data_dir, split)
    rng = np.random.default_rng(seed)

    labels = ["uav"] * n_per + ["bird"] * n_per
    rng.shuffle(labels)
    rows = []
    for i, cls in enumerate(labels):
        sid = f"STR_{ID_DATE}_{start_index + i:03d}"
        geo = draw_geometry(rng, supp)
        if cls == "uav":
            s, tr = simulate_uav_100(t, geo, supp["drone"], rng, lam)
            lo, hi = base["drone"]["num_scatter_points_range"]
        else:
            s, tr = simulate_bird_100(t, geo, base["bird"], supp["bird"], rng, lam)
            lo, hi = base["bird"]["num_scatter_points_range"]
        if not lo <= tr["n_scatter_points"] <= hi:
            raise ValueError(f"{cls} có {tr['n_scatter_points']} điểm, ngoài [{lo}, {hi}] của config")
        snr_db = float(rng.uniform(*base["snr_db_range"]))
        x = add_awgn(s, snr_db, rng).astype(np.complex64)[None, :]
        np.save(data_dir / f"{sid}.npy", x)

        gt = {
            "sample_id": sid,
            "class": cls,
            "num_rotors": tr["num_rotors"],
            "rotor_freq": tr["rotor_freq"],
            "flapping_freq": tr["flapping_freq"],
            "motion_state": base["drone" if cls == "uav" else "bird"]["motion_state"],
            "radial_velocity": round(geo["v_rad"], 3),
            "true_body_doppler_hz": round(2 * geo["v_rad"] / lam, 2),
            "n_scatter_points": tr["n_scatter_points"],
            "n_body_points": tr["n_body_points"],
            "snr_db": round(snr_db, 2),
            "range": round(geo["R0"], 2),
            "azimuth": round(float(np.rad2deg(geo["az"])), 2),
            "elevation": round(float(np.rad2deg(geo["el"])), 2),
            "generator": "advanced_100pts",
        }
        for k in ("points_per_blade", "points_per_wing", "blade_radius_power", "blade_amp_taper_power",
                  "blade_tip_amp"):
            if k in tr:
                gt[k] = tr[k]
        for k in ("flap_amplitude_deg", "wing_length_m"):
            if k in tr:
                gt[k] = round(tr[k], 3)
        save_json(gt, gt_dir / f"{sid}_gt.json")
        rows.append({"sample_id": sid, "file": f"{sid}.npy", "class": cls, "snr_db": gt["snr_db"],
                     "radial_velocity": gt["radial_velocity"], "body_doppler_hz": gt["true_body_doppler_hz"],
                     "rotor_freq": gt["rotor_freq"], "flap_amplitude_deg": gt.get("flap_amplitude_deg"),
                     "n_scatter_points": gt["n_scatter_points"], "range_m": gt["range"],
                     "elevation_deg": gt["elevation"]})
        print(f"{sid}  {cls:4s}  {tr['n_scatter_points']} điểm  SNR={snr_db:6.2f} dB  "
              f"f_D,body={gt['true_body_doppler_hz']:8.1f} Hz")
    write_manifest(data_dir, split, [r["sample_id"] for r in rows], fs, fc, t.size)
    cols = list(rows[0].keys())
    with open(gt_dir / f"danh_sach_mau_{split}.csv", "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for row in rows:
            f.write(",".join("" if row[c] is None else str(round(row[c], 3) if isinstance(row[c], float) else row[c])
                             for c in cols) + "\n")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "advanced_100pts_hard_generator.json"))
    ap.add_argument("--split", choices=["eval", "train"], default="eval")
    ap.add_argument("--start-index", type=int, default=None, help="chỉ số XXX đầu tiên (mặc định lấy từ config, không có thì eval=1, train=501)")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "advanced" / "hard_100pts"),
                    help="eval → <out-dir>/eval (.npy + manifest.json) + <out-dir>/tests (_gt.json + "
                         "danh_sach_mau_eval.csv); train → <out-dir>/train")
    a = ap.parse_args(argv)
    cfg = load_json(a.config)
    out = Path(a.out_dir)
    supp = cfg["agreed_supplement"]
    start = (a.start_index if a.start_index is not None
             else supp.get("start_index_eval", 1) if a.split == "eval" else supp.get("start_index_train", 501))
    if a.split == "eval":
        generate(cfg, "eval", out / "eval", out / "tests", start)
    else:
        generate(cfg, "train", out / "train", out / "train", start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
