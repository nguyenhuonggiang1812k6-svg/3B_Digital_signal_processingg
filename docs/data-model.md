# Data model — Baseline v1.0 (nhóm 3B)

Nguồn tham số:

1. **Baseline.xlsx v1.0** (3 nhóm thống nhất, cập nhật 2026-11-25) → bảng 2a, khối `from_baseline`.
2. **Phần bổ sung 3 nhóm chốt ngày 2026-12-08** cho các tham số Baseline.xlsx chưa ghi → bảng 2b,
   khối `agreed_supplement` của [`configs/baseline_generator.json`](../configs/baseline_generator.json).

## 1. Mô hình tín hiệu baseline

```
        radar CW, fc = 5.8 GHz (λ = 5.17 cm), fs = 100 kHz, I/Q phức
        ┌──────────────┐
  Tx ──►│  mục tiêu    │── echo ──► s(t) = Σ_k a_k·exp(-j4π R_k(t)/λ) + w(t)
        │  K điểm      │                         w ~ CN(0,σ²)  (Gauss)
        └──────────────┘            clutter = 0  → không có thành phần tĩnh
```

| Mục tiêu | Điểm tán xạ | Chuyển động |
|---|---|---|
| UAV 4 cánh | 9 điểm: 1 thân (a=1) + 4 rotor × 2 lá × 1 điểm ở mũi lá (a=0.25) | thân bay thẳng đều; rotor quay f_rot, rotor chéo ngược chiều |
| Chim | 1 thân (a=1) + 2 cánh × K điểm (tổng 5/7/9 điểm) | thân bay thẳng đều; cánh vỗ θ(t)=A·sin(2π·5t+φ0), A∈[15°,45°] |

Doppler tức thời của điểm k: `f_k(t) = -(2/λ)·dR_k/dt` (tiến lại → f > 0).
SNR định nghĩa trên toàn băng fs: `SNR = mean|s|² / σ²`.

## 2. Bảng tham số

### 2a. Lấy trực tiếp từ Baseline

| Biến (code) | Ý nghĩa | Đơn vị | Giá trị | Vị trí trong code |
|---|---|---|---|---|
| `radar_type` | loại radar | – | CW | `configs/baseline_generator.json › from_baseline` |
| `fc_hz` | tần số sóng mang | Hz | 5.8e9 (Baseline có cả 13 GHz; nhóm 3B chọn 5.8) | như trên; dùng ở `generate()` → `lam = C0/fc` |
| `fs_hz` | tần số lấy mẫu | Hz | 100 000 | như trên; `t = arange(N)/fs` |
| `window` | cửa sổ STFT | – | Hanning | `configs/stft_hanning_128.json`, `baseline_stft()` |
| `nperseg` | độ dài cửa sổ | mẫu | 128 (1.28 ms) | như trên |
| `noverlap` / `overlap_pct` | chồng lấp | mẫu / % | 96 / 75 % | như trên |
| `hop_size` | bước dịch khung | mẫu | 32 (0.32 ms) | như trên |
| `nfft` | số điểm FFT | mẫu | 256 (bin 390.6 Hz) | như trên |
| `num_rotors` | số rotor UAV | – | 4 | `simulate_uav()` |
| `motion_state` | trạng thái bay | – | forward_flight (bay thẳng đều) | `draw_geometry()` |
| `num_wings` | số cánh chim | – | 2 | `simulate_bird()` |
| `flapping_freq_hz` | tần số vỗ cánh | Hz | 5 | `simulate_bird()` |
| `flap_amplitude_deg_range` | biên độ vỗ | độ | 15–45 | `simulate_bird()` |
| `num_scatter_points_range` | số điểm phản xạ (dòng 32, áp dụng cho cả chim và drone) | điểm | 5–9. Chim: 5/7/9 (đối xứng 2 cánh); drone: 9 (thân + 8 mũi lá) | `simulate_bird()`, kiểm tra drone ở `generate()` |
| `noise` | nhiễu | – | Gauss phức | `add_awgn()` |
| `clutter_level` | clutter | – | 0 (không có) → metadata ghi `"none"` (Baseline liệt kê low/medium/high nhưng chốt clutter = 0) | `generate()` |
| `snr_db_range` | SNR | dB | U[-5, 20] (Baseline: mỗi nhóm tự chọn trong khoảng này) | `generate()` |
| Quy tắc phân loại | B > T0 → uav, ngược lại bird | Hz | T0 dò trên tập train (hiện 3710.9 Hz) | `calibrate_threshold.py` → `configs/stft_hanning_128.json`, dùng ở `cuas_detector.detect()` |

### 2b. Bổ sung đã chốt (3 nhóm, 2026-12-08) — tham số Baseline.xlsx v1.0 chưa ghi

Tất cả nằm trong `configs/baseline_generator.json › agreed_supplement`; hình học dùng ở `draw_geometry()`,
drone ở `simulate_uav()`, chim ở `simulate_bird()`, số mẫu/seed/thời lượng ở `generate()`.

| Biến | Ý nghĩa | Đơn vị | Giá trị chốt | Ảnh hưởng |
|---|---|---|---|---|
| `duration_s` | độ dài 1 mẫu | s | 1.0 (100 000 mẫu, 3 121 khung STFT) | chim 5 Hz cần ≥ 0.2 s/chu kỳ |
| `n_samples_per_class_*` | số mẫu/lớp | mẫu | 10 eval (20 mẫu) + 50 train (100 mẫu, seed khác) | độ tin cậy metrics |
| `seed_eval`, `seed_train` | seed | – | 2026, 1125 | tái lập |
| `range_m` | khoảng cách | m | U[100, 400] | chỉ hình học (CW không đo cự ly) |
| `azimuth_deg` / `elevation_deg` | góc | độ | U[-60,60] / U[5,30] | hình chiếu chuyển động lên LOS |
| `speed_mps`, `aspect_angle_deg` | tốc độ bay, góc hướng bay so với LOS | m/s, độ | U[5,15], U[0,60] | Doppler thân |
| `rotor_freq_hz` | tốc độ quay rotor | vòng/s | U[80, 130] | Doppler mũi lá, chu kỳ dao động micro-Doppler |
| `n_blades_per_rotor` | số lá/rotor | lá | 2 | năng lượng micro-Doppler dao động ở 2·f_rot |
| `blade_length_m` | chiều dài lá | m | 0.12 | f_tip = 2·2πf_rot·L/λ ≈ 2.3–3.8 kHz |
| `arm_length_m` | cánh tay đòn rotor | m | 0.16 | – |
| `points_per_blade` | số điểm trên 1 lá | điểm | 1, ở mũi lá (đổi từ 12 ngày 2026-12-08 để drone có 9 điểm theo dòng 32) | micro-Doppler là các đường sin liên tục ±f_tip |
| `blade_amp_rel_body` | biên độ điểm mũi lá / thân | – | 0.25 | **quyết định SNR của micro-Doppler UAV** |
| `wing_length_m` | sải 1 cánh chim | m | U[0.25, 0.40] | v_tip ≤ A·2πf·L ≈ 10 m/s → ≤ 380 Hz |
| `wing_point_amp_rel_body` | biên độ điểm cánh / thân | – | 0.3 | – |

Chưa định nghĩa: dữ liệu advanced (`src/data_generator/advanced/` để trống).

## 3. Nhận xét vật lý cần 3 nhóm lưu ý

1. **fc mâu thuẫn**: dòng 21 ghi 5.8 GHz, dòng 25 ghi 13 GHz. Code dùng 5.8 GHz theo lựa chọn của nhóm 3B (2026-12-08).
2. **STFT không phân giải được micro-Doppler chim.** Với fs = 100 kHz, nperseg = 128:
   độ rộng bin = fs/nfft = 390.6 Hz, độ phân giải thực (mainlobe Hann) ≈ 2·fs/nperseg ≈ 1.56 kHz.
   Micro-Doppler cánh chim ở 5.8 GHz chỉ ≤ ~380 Hz, tức nằm gọn trong mainlobe. Bandwidth đo được
   của chim (≈ 0–2.3 kHz) chủ yếu là **độ rộng cửa sổ + rò phổ**, không phải chuyển động cánh.
   Phân loại vẫn chạy vì micro-Doppler UAV rộng hơn nhiều (± 2–4 kHz).
3. **`tensor_shape` mẫu [128, 256]** tương ứng 128 khung × hop 32 ≈ 42 ms dữ liệu, ngắn hơn
   1 chu kỳ vỗ cánh (200 ms). Repo này lưu I/Q thô dạng CSV (3 cột t_s, I, Q, 100 000 dòng; Baseline cho
   phép "I/Q hoặc Spectrogram" và đường dẫn .csv), spectrogram `[256 bin × 3121 khung]` tính trong thuật toán.
4. **Ước lượng f_rot**: 4 rotor cùng tốc độ nhưng lệch pha ngẫu nhiên → dao động năng lượng của các rotor
   có thể đan xen, triệt tiêu hài 2·f_rot, ước lượng có thể nhảy lên 2× (gặp ở 5/50 UAV khi chạy thử 100 mẫu; 10 UAV của bộ 20 mẫu hiện tại không bị).

## 4. Giới hạn mô hình

- Không có clutter, multipath, suy hao theo cự ly, RCS phụ thuộc góc (amplitude hằng).
- Mỗi lá chỉ là 1 điểm tán xạ ở mũi (không mô phỏng lá liền) → không có hiện tượng chớp (blade flash),
  không có độ xoắn (pitch).
- Rotor cùng tốc độ, không có điều khiển (thực tế 4 rotor lệch nhau vài %).
- Chim chỉ có vỗ cánh dihedral đối xứng, không có xoắn cánh/nhún thân.
