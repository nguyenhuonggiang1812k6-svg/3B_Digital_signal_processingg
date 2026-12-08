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

Mỗi mẫu = 1 file `<sample_id>.csv` + nhãn thật `data/tests/<sample_id>_gt.json` (có `snr_db` để kiểm tra dải SNR
và vẽ độ chính xác theo SNR). Nếu cạnh file CSV có file metadata `.json` cùng tên (gói Baseline gốc) thì kiểm tra
thêm fs, SNR, STFT, shape khai báo trong đó.

| Điều kiện | Mã lỗi |
|---|---|
| sample_id khớp tên .csv / .json / _gt.json; `tensor_file` trong .json trỏ đúng file .csv | `mismatch_id` |
| file tín hiệu là .csv, tiêu đề `t_s,I,Q`, cả file đúng 3 cột, ≥ 128 dòng; shape, dtype thực = khai báo | `invalid_tensor_shape` |
| không có dòng thiếu ô, ô trống, chữ, NaN, Inf | `corrupted_data_nan` |
| fs > 0, `t_s` tăng (và khớp fs trong .json nếu có, ±1 %), snr_db trong nhãn thật ∈ [-10, 30], STFT = Hann/128/96/256/32 | `out_of_range_parameter` |
| không tìm thấy file .csv (hoặc .json khi chạy kiểu Baseline) | thiếu tệp (exit 2) |

```bash
python src/evaluator/evaluate.py
```
Kết quả mẫu (tập eval 20 mẫu = 10 uav + 10 bird, seed 2026, drone 9 điểm, T0 = 3711 Hz):

| Metric | Giá trị |
|---|---|
| Accuracy | 100 % (20/20) |
| UAV: P / R / F1 | 1.00 / 1.00 / 1.00 |
| Bird: P / R / F1 | 1.00 / 1.00 / 1.00 |
| CM (hàng = thật uav/bird, cột = dự đoán uav/bird) | [[10, 0], [0, 10]] |
| MAE / RMSE f_rot (10 UAV) | 0.010 / 0.014 Hz (10/10 sai < 0.1 Hz) |
| Time_avg | ≈ 55 ms/mẫu |

Đúng 100 % trên toàn bộ 20 mẫu (SNR thực tế −3.0…18.0 dB, dải sinh −5…20 dB).
Lưu ý: ước lượng f_rot vẫn có thể nhảy 2× khi 4 rotor đan xen (xem docs/data-model.md §3 mục 4). Xem `artifacts/evaluation/`.
