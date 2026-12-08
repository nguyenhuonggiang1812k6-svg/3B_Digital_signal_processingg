# Baseline data

Bộ dữ liệu đánh giá chính thức, **đã có sẵn trên git**. Mỗi mẫu gồm 2 file cùng tên,
sample_id STR_20261208_001…020 (20 mẫu: 10 uav + 10 bird, thứ tự trộn ngẫu nhiên):

| File | Nội dung |
|---|---|
| `<sample_id>.csv` | tín hiệu I/Q, 3 cột `t_s, I, Q`, 100 000 dòng (1 s ở fs = 100 kHz), ≈ 3.2 MB |
| `<sample_id>.json` | metadata (**tùy chọn**): fs, SNR, góc, stft_params, `tensor_file` trỏ tới file .csv |

Thuật toán nhận thẳng file `.csv` (`--input data/baseline/STR_20261208_001.csv`); file `.json` có thì dùng để kiểm tra thêm.

Nhãn thật nằm ở `data/tests/<sample_id>_gt.json`.

[`danh_sach_mau_eval.csv`](danh_sach_mau_eval.csv) là bảng tóm tắt cả 20 mẫu (nhãn, SNR, vận tốc, f_rot, ...),
mở bằng Excel; `manifest_eval.json` là bản JSON của bảng này (kèm seed, fc, fs).
Hình tổng quan: [`artifacts/figures/fig_dataset_overview.png`](../../artifacts/figures/fig_dataset_overview.png).

Dung lượng ≈ 64 MB (≈ 3.2 MB/mẫu). Sinh lại (ra đúng các file này, khoảng 5 s):
`python src/data_generator/baseline/generate_baseline.py --split eval` (seed 2026).
