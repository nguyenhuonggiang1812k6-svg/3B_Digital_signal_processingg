# Interface specification — v1.0 (Baseline chung 3 nhóm)

## 1. Problem definition

Radar **CW** (fc = 5.8 GHz, fs = 100 kHz) quan sát 1 mục tiêu bay thẳng đều. Từ tín hiệu I/Q,
phân loại **UAV 4 cánh** hay **chim** dựa trên **bandwidth micro-Doppler**:
`STFT → micro-Doppler → B → B > T0 ? uav : bird`. Lớp `clutter` có trong schema nhưng
Baseline đặt clutter = 0 nên tập dữ liệu không có mẫu clutter.

## 2. Input data (gói dữ liệu)

| Thành phần | Đường dẫn | Nội dung |
|---|---|---|
| Measured | `data/baseline/<sample_id>.npy` | I/Q phức `complex64`, shape `[1, N]` (channels, time), N = fs·duration |
| Metadata | `data/baseline/<sample_id>.json` | sample_id, version, timestamp, fs, stft_params, tensor_file, tensor_shape, dtype, scale, range, azimuth, elevation, radial_velocity, snr_db, clutter_level, fc (GHz) |
| Ground truth | `data/tests/<sample_id>_gt.json` | class, num_rotors, rotor_freq, flapping_freq, motion_state, radial_velocity, true_body_doppler_hz |

`sample_id` = `STR_YYYYMMDD_XXX`. Nhãn (class, rotor_freq, ...) chỉ nằm trong file GT để thuật
toán không đọc được nhãn. `radial_velocity` > 0 nghĩa là **tiến lại gần** radar (Doppler dương).

## 3. Algorithm output (`artifacts/predictions/<sample_id>.json`)

| Field | Type | Unit | Description |
|---|---|---|---|
| `sample_id` | str | – | trùng đầu vào |
| `predicted_class` | str | uav/bird/clutter | nhãn dự đoán |
| `confidence_score` | float | 0–1 | `1/(1+exp(-|B−T0|/(0.1·T0)))` (heuristic, 0.5 = đúng ngưỡng) |
| `estimated_doppler_shift_hz` | float | Hz | Doppler thân |
| `estimated_rotor_freq_hz` | float/null | Hz | null nếu dự đoán bird |
| `processing_time_ms` | float | ms | thời gian xử lý 1 mẫu |
| `micro_doppler_bandwidth_hz`, `threshold_T0_hz` | float | Hz | trường phụ để phân tích |

Đầu ra tổng hợp: `artifacts/evaluation/results.csv` — 3 cột `filename, label_goc, label_du_doan`.

## 4. Program entry point

```text
python src/algorithm/run_detection.py --input data/baseline/STR_20261208_001.json \
       --config configs/stft_hanning_128.json --output artifacts/predictions/STR_20261208_001.json
```
Exit code: 0 thành công · 2 thiếu tệp · 3 sai định dạng/tham số (mã lỗi Baseline in ra stderr:
`mismatch_id`, `invalid_tensor_shape`, `corrupted_data_nan`, `out_of_range_parameter`).

## 5. Versioning and compatibility

- Interface version: v1.0
- Latest change: 2026-12-08 — code theo Baseline.xlsx v1.0 + phần bổ sung 3 nhóm chốt cùng ngày, fc = 5.8 GHz
- Backward-compatibility policy: STFT (Hann/128/96/256/32) là cố định; mọi thay đổi phải được 3 nhóm thống nhất.
