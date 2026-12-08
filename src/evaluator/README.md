# Evaluator and validator

| File | Vai trò |
|---|---|
| `evaluate.py` | metrics + `results.csv` (filename, label_goc, label_du_doan) + hình |
| `validate_dataset.py` | kiểm tra 4 điều kiện hợp lệ cho cả tập |
| `../common/cuas_common.py › validate_sample()` | logic kiểm tra dùng chung |

## Metric

| Metric | Công thức | Đơn vị |
|---|---|---|
| Accuracy | Σ đúng / N | % |
| Precision P_c | TP_c / (số mẫu dự đoán là c) | 0–1 |
| Recall R_c | TP_c / (số mẫu thật là c) | 0–1 |
| F1 | 2PR/(P+R) | 0–1 |
| Confusion matrix | 3×3 uav/bird/clutter, hàng = thật, cột = dự đoán | – |
| MAE / RMSE rotor_freq | trên các mẫu UAV có ước lượng | Hz |
| Time_avg | trung bình `processing_time_ms` | ms |

## Điều kiện hợp lệ → mã lỗi (mẫu bị loại, ghi `artifacts/evaluation/evaluator.log`)

| Điều kiện | Mã lỗi |
|---|---|
| sample_id khớp tên .npy / .json / _gt.json | `mismatch_id` |
| shape, dtype thực = khai báo | `invalid_tensor_shape` |
| không NaN/Inf | `corrupted_data_nan` |
| fs > 0, snr_db ∈ [-10, 30], STFT = Hann/128/96/256/32 | `out_of_range_parameter` |

```bash
python src/evaluator/evaluate.py
```
Kết quả mẫu (tập eval 100 mẫu = 50 uav + 50 bird, seed 2026, T0 = 2539 Hz):

| Metric | Giá trị |
|---|---|
| Accuracy | 86 % (86/100) |
| UAV: P / R / F1 | 1.00 / 0.72 / 0.84 |
| Bird: P / R / F1 | 0.78 / 1.00 / 0.88 |
| CM (hàng = thật uav/bird, cột = dự đoán uav/bird) | [[36, 14], [0, 50]] |
| MAE / RMSE f_rot (36 UAV) | 7.0 / 24.4 Hz (33/36 sai < 0.1 Hz; 3 mẫu nhảy 2×) |
| Time_avg | ≈ 50 ms/mẫu |

14 UAV bị nhận nhầm là chim đều có SNR ≤ 2.2 dB; từ SNR ≥ 5 dB đúng 100 %. Xem `artifacts/evaluation/`.
