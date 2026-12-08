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
Kết quả mẫu (tập eval 100 mẫu = 50 uav + 50 bird, seed 2026, drone 9 điểm, T0 = 3711 Hz):

| Metric | Giá trị |
|---|---|
| Accuracy | 100 % (100/100) |
| UAV: P / R / F1 | 1.00 / 1.00 / 1.00 |
| Bird: P / R / F1 | 1.00 / 1.00 / 1.00 |
| CM (hàng = thật uav/bird, cột = dự đoán uav/bird) | [[50, 0], [0, 50]] |
| MAE / RMSE f_rot (50 UAV) | 10.0 / 31.7 Hz (45/50 sai < 0.1 Hz; 5 mẫu nhảy 2×) |
| Time_avg | ≈ 55 ms/mẫu |

Đúng 100 % trên toàn dải SNR −5…20 dB. Xem `artifacts/evaluation/`.
