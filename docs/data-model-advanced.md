# Data model — bộ advanced `hard_100pts` (nhóm 3B, 2026-12-16)

Bộ dữ liệu thử thách: **drone và chim đều có đúng 100 điểm phản xạ**, các điểm trên lá drone được bố trí để
thuật toán dựa trên độ rộng micro-Doppler (B > T0 → drone) khó nhận ra drone. Dữ liệu baseline
([data-model.md](data-model.md)) **giữ nguyên**, bộ này nằm riêng trong `data/advanced/hard_100pts/`.

| Thành phần | Đường dẫn |
|---|---|
| Generator | [`src/data_generator/advanced/generate_100pts.py`](../src/data_generator/advanced/generate_100pts.py) |
| Cấu hình | [`configs/advanced_100pts_hard_generator.json`](../configs/advanced_100pts_hard_generator.json) |
| Dữ liệu eval (20 mẫu) | `data/advanced/hard_100pts/eval/` (CSV) + `data/advanced/hard_100pts/tests/` (`_gt.json`) |
| Tập train (100 mẫu, không commit) | `data/advanced/hard_100pts/train/` |
| Kết quả, hình | `artifacts/advanced/hard_100pts/` |
| Chạy lại toàn bộ | `./run_advanced.sh` (≈ 40 s, seed cố định) |

## 1. Cái gì giữ nguyên, cái gì thay đổi

Giữ nguyên so với Baseline v1.0 + phần 3 nhóm chốt 2026-12-08: radar CW, fc = 5.8 GHz, fs = 10 kHz, 1 s/mẫu,
định dạng CSV `t_s, I, Q`, nhiễu Gauss, clutter = 0, SNR U[−5, 20] dB, cự ly/góc/vận tốc, 4 rotor × 2 lá,
f_rot U[80, 130] vòng/s, lá dài 0.12 m, cánh tay đòn 0.16 m, **tổng biên độ mỗi lá 0.25**, chim vỗ 5 Hz,
biên độ vỗ 15–45°, sải cánh U[0.25, 0.40] m, **tổng biên độ mỗi cánh 0.6**, tổng biên độ thân = 1.

Thay đổi:

| | Baseline | hard_100pts |
|---|---|---|
| Số điểm drone | 9 = 1 thân + 8 mũi lá | **100** = 4 thân (4 động cơ, 0.25 mỗi điểm) + 4 rotor × 2 lá × 12 điểm |
| Số điểm chim | 5 / 7 / 9 | **100** = 2 thân (đầu, đuôi ±0.10 m, 0.5 mỗi điểm) + 2 cánh × 49 điểm rải đều |
| Điểm trên lá drone | 1 điểm ở mũi lá, a = 0.25 | 12 điểm, điểm k ở r_k = L·(k/12)², a_k ∝ (1 − k/12 + 1/12)² |
| Mã mẫu | STR_20261208_001–020 | STR_20261216_101–120 (train 601–700) |
| Seed | 2026 / 1125 | 20261216 / 1216 |

Số điểm 100 vượt dòng 32 của Baseline (5–9 điểm), vì vậy đây là dữ liệu **advanced**, không thay dữ liệu baseline.

Bố trí 12 điểm trên một lá (L = 0.12 m, tổng biên độ 0.25):

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 (mũi) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r [cm] | 0.08 | 0.33 | 0.75 | 1.33 | 2.08 | 3.00 | 4.08 | 5.33 | 6.75 | 8.33 | 10.08 | 12.00 |
| a_k | 0.0554 | 0.0465 | 0.0385 | 0.0312 | 0.0246 | 0.0189 | 0.0139 | 0.0096 | 0.0062 | 0.0035 | 0.0015 | 0.0004 |

Hai tham số trong config: `blade_radius_power` = 2 (dồn điểm về gốc), `blade_amp_taper_power` = 2 (biên độ giảm ra mũi).
Đặt 1 và 0 thì generator sinh bản 100 điểm rải đều, biên độ bằng nhau.

## 2. Vì sao mô hình này hợp lý

- Gốc lá dày và rộng, gắn với moay-ơ và động cơ kim loại nên phản xạ mạnh; mũi lá mỏng, hẹp, thường bằng nhựa hoặc
  composite nên phản xạ yếu. Vì vậy nhiều tâm phản xạ hơn ở gần gốc và biên độ giảm dần ra mũi là có cơ sở.
- Thân drone là 4 động cơ ở đầu 4 cánh tay đòn (các khối kim loại lớn nhất), thân chim là đầu và đuôi. Các điểm thân
  gắn cứng với nhau nên Doppler thân không đổi, chỉ biên độ tổng dao động nhẹ do giao thoa.
- Tổng phản xạ của lá, cánh và thân giữ như baseline, nên "độ sáng" của mục tiêu không đổi, chỉ cách năng lượng
  phân bố dọc lá thay đổi.

## 3. Ảnh hưởng tới phổ và tới thuật toán

- Doppler của điểm k trên lá ∝ r_k, nên mép micro-Doppler ±f_tip (2.3–3.8 kHz quanh thân) chỉ do vài điểm ngoài cùng
  tạo ra, mà các điểm này phản xạ rất yếu (mũi lá bằng 1/144 điểm gốc). Ở SNR thấp hoặc trung bình, mép phổ chìm
  dưới "sàn nhiễu + 3 dB" → B đo được nhỏ hơn nhiều so với 2·f_tip.
- Năng lượng micro-Doppler dồn về gần thân (vài trăm Hz), đúng vùng của chim, nên drone dễ bị nhận thành chim.
- Không có aliasing: Doppler lớn nhất vẫn ≤ 578 + 3790 = 4368 Hz < 5 kHz như baseline.
- Chim: B vẫn ≤ khoảng 400 Hz (giới hạn vật lý của vỗ 5 Hz, cánh ≤ 0.4 m), cách bố trí điểm cánh không làm chim
  khó hơn trong khuôn Baseline.

## 4. Kết quả thuật toán 3B (giữ nguyên) trên 20 mẫu eval

| | Baseline | hard_100pts, T0 = 2246.1 Hz | hard_100pts, T0 dò lại = 410.2 Hz |
|---|---|---|---|
| Accuracy | 100 % | **70 %** | 85 % |
| Drone nhận đúng | 10/10 | 4/10 | 7/10 |
| Chim nhận đúng | 10/10 | 10/10 | 10/10 |
| ROC–AUC (điểm số = B) | 1.000 | 0.925 | 0.925 |

- B đo được: drone 0, 78, 195, 703, 1133, 1211, 3125, 3164, 3672, 3789 Hz; chim 0–312 Hz. **Không có T0 nào đạt quá 85 %**
  (3 drone có B ≤ 312 Hz, lẫn hẳn vào vùng của chim).
- Drone bị bỏ sót gồm cả mẫu SNR 15 dB (STR_20261216_114, B = 1133 Hz), xem `figures/fig_pipeline_drone_bi_bo_sot.png`.
- T0 dò lại trên tập train của bộ này (100 mẫu): chim B 0–391 Hz, drone B 0–3477 Hz, T0 = 410.2 Hz (train 90 %).
  T0 này chỉ lưu trong `artifacts/advanced/hard_100pts/config_T0_retuned.json`; `configs/stft_hanning_128.json` giữ T0 = 2246.1 Hz.
- f_rot của các drone nhận đúng: MAE 0.11 Hz (T0 gốc, 4 mẫu), 0.24 Hz (T0 dò lại, 7 mẫu).

Hình và bảng: `artifacts/advanced/hard_100pts/` — `fig_so_sanh_voi_baseline.png`, `bang_ket_qua_tung_mau.csv`,
`figures/` (tổng quan phổ 20 mẫu, pipeline, dò T0), `evaluation/` và `evaluation_T0_retuned/`
(accuracy theo SNR, ma trận nhầm lẫn, ROC, metrics.json, results.csv).

## 5. Giới hạn

- Các điểm trên lá là điểm rời, không mô phỏng lá liền (không có blade flash), như baseline.
- Bố trí điểm (p = 2, q = 2) là lựa chọn của nhóm 3B để làm khó; Baseline không quy định phần này.
- Mũi lá rất yếu nên ở SNR cao drone vẫn nhận ra được, ở SNR thấp gần như không — đây là chủ ý của bộ thử thách.
