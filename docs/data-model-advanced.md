# Data model — bộ advanced `hard_100pts` (nhóm 3B, 2026-12-16; 100 mẫu `.npy` từ 2026-12-18)

Bộ dữ liệu thử thách: **drone và chim đều có đúng 100 điểm phản xạ**, các điểm trên lá drone được bố trí để
thuật toán dựa trên độ rộng micro-Doppler (B > T0 → drone) khó nhận ra drone. Dữ liệu baseline
([data-model.md](data-model.md)) **giữ nguyên**, bộ này nằm riêng trong `data/advanced/hard_100pts/`.

| Thành phần | Đường dẫn |
|---|---|
| Generator | [`src/data_generator/advanced/generate_100pts.py`](../src/data_generator/advanced/generate_100pts.py) |
| Cấu hình | [`configs/advanced_100pts_hard_generator.json`](../configs/advanced_100pts_hard_generator.json) |
| Dữ liệu eval (100 mẫu, đem đi thách đấu) | `data/advanced/hard_100pts/eval/` (100 file `.npy` + `manifest.json` + `README.md`, không có nhãn) + `data/advanced/hard_100pts/tests/` (`_gt.json` + `danh_sach_mau_eval.csv`, có nhãn) |
| Tập train (100 mẫu `.npy`, không commit) | `data/advanced/hard_100pts/train/` |
| Kết quả, hình | `artifacts/advanced/hard_100pts/` |
| Chạy lại toàn bộ | `./run_advanced.sh` (≈ 85 s, seed cố định, sinh lại trùng từng byte) |

## 1. Cái gì giữ nguyên, cái gì thay đổi

Giữ nguyên so với Baseline v1.0 + phần 3 nhóm chốt 2026-12-08: radar CW, fc = 5.8 GHz, fs = 10 kHz, 1 s/mẫu,
nhiễu Gauss, clutter = 0, SNR U[−5, 20] dB, cự ly/góc/vận tốc, 4 rotor × 2 lá,
f_rot U[80, 130] vòng/s, lá dài 0.12 m, cánh tay đòn 0.16 m, **tổng biên độ mỗi lá 0.25**, chim vỗ 5 Hz,
biên độ vỗ 15–45°, sải cánh U[0.25, 0.40] m, **tổng biên độ mỗi cánh 0.6**, tổng biên độ thân = 1.

Thay đổi:

| | Baseline | hard_100pts |
|---|---|---|
| Số điểm drone | 9 = 1 thân + 8 mũi lá | **100** = 4 thân (4 động cơ, 0.25 mỗi điểm) + 4 rotor × 2 lá × 12 điểm |
| Số điểm chim | 5 / 7 / 9 | **100** = 2 thân (đầu, đuôi ±0.10 m, 0.5 mỗi điểm) + 2 cánh × 49 điểm rải đều |
| Điểm trên lá drone | 1 điểm ở mũi lá, a = 0.25 | 12 điểm, điểm k ở r_k = L·(k/12)², a_k ∝ (1 − k/12 + 1/12)² |
| Mã mẫu | STR_20261208_001–020 | STR_20261216_101–200 (train 601–700) |
| Số mẫu eval | 20 (10 drone + 10 chim) | **100** (50 drone + 50 chim, xáo thứ tự) |
| Định dạng | CSV 3 cột `t_s, I, Q` | **mỗi mẫu 1 file `.npy`**, complex64 `[1, 10000]` = I + jQ, + `manifest.json` (fs = 10 kHz, fc, danh sách mẫu, không có nhãn) |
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

## 4. Kết quả thuật toán 3B (giữ nguyên) trên 100 mẫu eval

| | Baseline (20 mẫu) | hard_100pts, T0 = 2246.1 Hz | hard_100pts, T0 dò lại = 410.2 Hz |
|---|---|---|---|
| Accuracy | 100 % | **58 %** | 88 % |
| Drone nhận đúng | 10/10 | 8/50 | 38/50 |
| Chim nhận đúng | 10/10 | 50/50 | 50/50 |
| ROC–AUC (điểm số = B) | 1.000 | 0.908 | 0.908 |

- B đo được: drone 0–3867 Hz (trung vị 1387 Hz, 5 mẫu B = 0), chim 0–391 Hz. 12/50 drone có B ≤ 391 Hz, lẫn hẳn vào
  vùng của chim, nên **không T0 nào đạt quá 88 %** (T0 tốt nhất trên chính tập eval cũng ≈ 410 Hz).
- Với T0 gốc, cả drone SNR cao cũng bị bỏ sót: STR_20261216_115 (SNR 18.1 dB, B = 1602 Hz), xem
  `figures/fig_pipeline_drone_bi_bo_sot.png`. Ở hình đó, FFT dài 1 s của micro-Doppler vẫn thấy rõ các vạch cách đều
  N_b·f_rot dù B nhỏ.
- 12 drone vẫn bị bỏ sót khi dùng T0 dò lại: 8 mẫu SNR < 0 dB, 4 mẫu SNR 3–10.5 dB.
- T0 dò lại trên tập train của bộ này (100 mẫu, nội dung trùng từng bit bản CSV trước) vẫn ra 410.2 Hz
  (train 90 %; chim B 0–391 Hz, drone B 0–3477 Hz). T0 này chỉ lưu trong
  `artifacts/advanced/hard_100pts/config_T0_retuned.json`; `configs/stft_hanning_128.json` giữ T0 = 2246.1 Hz.
- f_rot của các drone nhận đúng: T0 gốc 8 mẫu, MAE 0.06 Hz (sai lớn nhất 0.12 Hz). T0 dò lại 38 mẫu: 34 mẫu sai < 1 Hz,
  nhưng 4 drone yếu (B 430–590 Hz, SNR 3–10 dB) bị ước lượng thành 1/2 hoặc 1/3 giá trị thật → MAE 6.4 Hz, RMSE 19.2 Hz.
- Bản trước (20 mẫu CSV, 2026-12-16): 70 % với T0 gốc, 85 % với T0 dò lại, ROC–AUC 0.925.

Hình và bảng: `artifacts/advanced/hard_100pts/` — `fig_so_sanh_voi_baseline.png`, `bang_ket_qua_tung_mau.csv`,
`figures/` (tổng quan phổ 100 mẫu, pipeline, dò T0), `evaluation/` và `evaluation_T0_retuned/`
(accuracy theo SNR, ma trận nhầm lẫn, ROC, metrics.json, results.csv).

## 5. Giới hạn

- Các điểm trên lá là điểm rời, không mô phỏng lá liền (không có blade flash), như baseline.
- Bố trí điểm (p = 2, q = 2) là lựa chọn của nhóm 3B để làm khó; Baseline không quy định phần này.
- Mũi lá rất yếu nên ở SNR cao drone vẫn nhận ra được, ở SNR thấp gần như không — đây là chủ ý của bộ thử thách.
