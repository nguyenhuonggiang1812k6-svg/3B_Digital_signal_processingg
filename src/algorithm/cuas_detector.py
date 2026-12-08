"""
cuas_detector.py — Thuật toán baseline: STFT → micro-Doppler → Bandwidth → ngưỡng T0.

Quy trình (đúng sheet Tong_Quan của Baseline):

  x[n] (I/Q) ─► [1] STFT Hann 128/96/256 ─► ước lượng Doppler thân f_body
             ─► [2] tách micro-Doppler: y[n] = HPF{ x[n]·e^{-j2π f_body n/fs} }
             ─► [3] STFT(y) → phổ trung bình theo thời gian P̄(f)
             ─► [4] Bandwidth B = f_max − f_min của các bin có P̄(f) > sàn nhiễu + k dB
             ─► [5] B > T0 → 'uav' ,  B ≤ T0 → 'bird'
             ─► [6] (nếu uav) f_rotor từ chu kỳ dao động năng lượng ngoài |f|>guard

Bước [2] là "MicroDoppler": dịch phổ để thân về 0 Hz rồi khử thành phần thân bằng
high-pass, phần còn lại chỉ là dao động của cánh quạt/cánh chim quanh thân.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cuas_common import baseline_stft  # noqa: E402


def estimate_body_doppler(x, fs, stft_cfg):
    """[1] Doppler thân: đỉnh phổ STFT trung bình, tinh chỉnh bằng FFT dài quanh đỉnh."""
    f, _, S = baseline_stft(x, fs, stft_cfg)
    Pm = np.mean(np.abs(S) ** 2, axis=1)
    f_coarse = f[np.argmax(Pm)]
    df = f[1] - f[0]
    # Tinh chỉnh: FFT toàn bản ghi (độ phân giải fs/N ≈ 1 Hz) trong ±1 bin STFT
    nfft = int(2 ** np.ceil(np.log2(len(x))))
    X = np.fft.fftshift(np.fft.fft(x * np.hanning(len(x)), nfft))
    fx = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))
    m = np.abs(fx - f_coarse) <= df
    return float(fx[m][np.argmax(np.abs(X[m]))]), float(f_coarse)


def extract_micro_doppler(x, fs, f_body, det):
    """[2] Đưa thân về 0 Hz và khử nó bằng Butterworth high-pass (lọc 2 chiều, pha 0)."""
    n = np.arange(len(x))
    xb = x * np.exp(-1j * 2 * np.pi * f_body * n / fs)
    sos = signal.butter(det["highpass_order"], det["body_highpass_hz"], btype="highpass",
                        fs=fs, output="sos")
    return signal.sosfiltfilt(sos, xb.real) + 1j * signal.sosfiltfilt(sos, xb.imag)


def micro_doppler_bandwidth(f, P_mean, k_db):
    """[4] B = f_max − f_min của các bin vượt sàn nhiễu (median) k dB."""
    floor = np.median(P_mean)
    mask = P_mean > floor * 10 ** (k_db / 10)
    if not np.any(mask):
        return 0.0, None, None, floor
    fb = f[mask]
    return float(fb.max() - fb.min()), float(fb.min()), float(fb.max()), float(floor)


def estimate_rotor_freq(Sy, t, f, det):
    """[6] Tần số quay từ chu kỳ dao động của năng lượng micro-Doppler.

    e(t) = Σ_{|f|>guard} |S(f,t)|². Doppler mũi lá f(t) = F·sin(2π f_rot t + φ) quét ra ngoài
    dải |f| > guard 2 lần mỗi vòng, nên với N_b lá (chẵn) e(t) dao động ở N_b·f_rot;
    N_b lẻ → 2·N_b·f_rot. Dùng harmonic sum để tránh bắt nhầm hài.
    """
    guard = det["rotor_band_guard_hz"]
    band = np.abs(f) > guard
    e = np.sum(np.abs(Sy[band, :]) ** 2, axis=0)
    if e.size < 16 or not np.any(e > 0):
        return None, None
    e = (e - e.mean()) * np.hanning(e.size)
    frame_rate = 1.0 / (t[1] - t[0])
    nfft = int(2 ** np.ceil(np.log2(8 * e.size)))
    E = np.abs(np.fft.rfft(e, nfft))
    fe = np.fft.rfftfreq(nfft, 1 / frame_rate)
    lo, hi = det["rotor_search_hz"]
    cand = (fe >= lo) & (fe <= hi)
    score = np.zeros_like(fe)
    for mh in (1, 2, 3):
        score[cand] += np.interp(mh * fe[cand], fe, E, right=0.0)
    flash = float(fe[cand][np.argmax(score[cand])])
    # Lưu ý: 4 rotor cùng tốc độ nhưng lệch pha → dao động của các rotor có thể đan xen làm
    # hài cơ bản 2·f_rot bị triệt tiêu, khi đó ước lượng nhảy lên 2× (xem docs/data-model.md).
    nb = int(det["n_blades_per_rotor"])
    rot = flash / nb if nb % 2 == 0 else flash / (2 * nb)
    return rot, flash


def detect(x, fs, cfg, keep_maps=False):
    """Chạy toàn pipeline trên 1 vector I/Q phức. Trả về dict kết quả."""
    stft_cfg, det = cfg["stft"], cfg["detector"]
    x = np.asarray(x).reshape(-1).astype(np.complex128)
    x = x - np.mean(x)                         # bỏ DC (thành phần tĩnh; clutter = 0 nên ~0)

    f_body, f_coarse = estimate_body_doppler(x, fs, stft_cfg)
    y = extract_micro_doppler(x, fs, f_body, det)
    f, t, Sy = baseline_stft(y, fs, stft_cfg)
    P_mean = np.mean(np.abs(Sy) ** 2, axis=1)
    bw, f_lo, f_hi, floor = micro_doppler_bandwidth(f, P_mean, det["bw_threshold_db"])

    T0 = det.get("T0_hz")
    if T0 is None:
        pred, conf = None, None
    else:
        pred = "uav" if bw > T0 else "bird"
        scale = det.get("confidence_scale_hz") or 0.1 * T0
        conf = float(1.0 / (1.0 + np.exp(-abs(bw - T0) / scale)))

    rotor, flash = (None, None)
    if pred == "uav" or (pred is None):
        rotor, flash = estimate_rotor_freq(Sy, t, f, det)

    out = dict(bandwidth_hz=bw, f_lo_hz=f_lo, f_hi_hz=f_hi, noise_floor=floor,
               f_body_hz=f_body, f_body_coarse_hz=f_coarse, predicted_class=pred,
               confidence_score=conf, rotor_freq_hz=rotor if pred != "bird" else None,
               flash_rate_hz=flash)
    if keep_maps:
        fx, tx, Sx = baseline_stft(x, fs, stft_cfg)
        out.update(f=f, t=t, S_raw=Sx, S_md=Sy, P_mean=P_mean)
    return out
