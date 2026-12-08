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
Kết quả mẫu (tập eval 20 mẫu, seed 2026): Acc 90 % (18/20), UAV P = 1.00 R = 0.80, bird P = 0.83 R = 1.00,
MAE f_rot ≈ 0.01 Hz (8 UAV phát hiện đúng). 2 UAV sai đều ở SNR < 1 dB. Xem `artifacts/evaluation/`.
