# Baseline data

`<sample_id>.npy` (I/Q complex64 [1, 100000]) + `<sample_id>.json` (metadata), sample_id STR_20261208_001…020 (20 mẫu: 10 uav + 10 bird).
Không commit (≈77 MB). Tạo lại: `python src/data_generator/baseline/generate_baseline.py --split eval`
(seed 2026, tái lập hoàn toàn). `manifest_eval.json` liệt kê class/SNR từng mẫu.
