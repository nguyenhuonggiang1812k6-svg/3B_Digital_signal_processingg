# Interface specification — v1.0 (Baseline chung 3 nhóm)

## 1. Problem definition

Radar **CW** (fc = 5.8 GHz, fs = 100 kHz) quan sát 1 mục tiêu bay thẳng đều. Từ tín hiệu I/Q,
phân loại **UAV 4 cánh** hay **chim** dựa trên **bandwidth micro-Doppler**:
`STFT → micro-Doppler → B → B > T0 ? uav : bird`. Lớp `clutter` có trong schema nhưng
Baseline đặt clutter = 0 nên tập dữ liệu không có mẫu clutter.

## 2. Input data (gói dữ liệu)

| Thành phần | Đường dẫn | Nội dung |
|---|---|---|
| Measured | `data/baseline/<sample_id>.csv` | **Chỉ nhận CSV.** 3 cột `t_s, I, Q`, N = fs·duration dòng (100 000 dòng = 1 s). Code đọc thành tensor `complex64` shape `[1, N]` = I + jQ |
| Metadata | `data/baseline/<sample_id>.json` | sample_id, version, timestamp, fs, stft_params, tensor_file (→ file .csv), tensor_shape `[1, N]`, dtype `complex64`, tensor_format, scale (`linear`), radar_type (`CW`), range, azimuth, elevation, radial_velocity, snr_db, clutter_level (`none` vì clutter = 0), fc (GHz) |
| Ground truth | `data/tests/<sample_id>_gt.json` | class, num_rotors, rotor_freq, flapping_freq, motion_state, radial_velocity, true_body_doppler_hz, n_scatter_points; chim thêm flap_amplitude_deg, wing_length_m |

`sample_id` = `STR_YYYYMMDD_XXX`. Nhãn (class, rotor_freq, ...) chỉ nằm trong file GT để thuật
toán không đọc được nhãn. `radial_velocity` > 0 nghĩa là **tiến lại gần** radar (Doppler dương).

File CSV tín hiệu (3 dòng đầu của `STR_20261208_001.csv`):
```text
t_s,I,Q
0.000000,1.74486065,-0.73606652
0.000010,1.94064736,-0.590413332
```
- Ghi với 9 chữ số có nghĩa → đọc lại ra đúng từng bit float32.
- File `.csv` được tìm **cạnh file `.json`** (`tensor_file` tính từ thư mục chứa file `.json`, hoặc là đường dẫn
  tuyệt đối). Không thấy thì báo thiếu tệp (exit 2), không dò sang thư mục khác của repo → dữ liệu của nhóm khác
  không bao giờ bị đọc nhầm sang file trùng tên của nhóm mình.
- Lỗi định dạng CSV → mã lỗi Baseline: không phải `.csv`, sai dòng tiêu đề, cả file ≠ 3 cột, số dòng ≠ khai báo
  → `invalid_tensor_shape`; một dòng thiếu ô, ô trống, chữ, NaN, Inf → `corrupted_data_nan`; `t_s` không tăng hoặc
  bước thời gian không khớp `fs` (±1 %) → `out_of_range_parameter`.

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
- Latest change: 2026-12-08 — tín hiệu đầu vào đổi từ .npy sang CSV (t_s, I, Q), bộ đánh giá 20 mẫu đưa lên git;
  code theo Baseline.xlsx v1.0 + phần bổ sung 3 nhóm chốt cùng ngày, fc = 5.8 GHz.
- Lưu ý tương thích: sheet Interface_Va_CLI của Baseline ghi Measured Data là `.npy / .npz / .h5`, còn sheet
  Baseline_Data_Model (dòng 6, `tensor_file`) cho phép cả `csv`. Nhóm 3B dùng CSV → cần báo 2 nhóm kia trước khi
  trao đổi dữ liệu.
- Backward-compatibility policy: STFT (Hann/128/96/256/32) là cố định; mọi thay đổi phải được 3 nhóm thống nhất.
