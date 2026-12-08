# Artifacts

| Đường dẫn | Sinh bởi |
|---|---|
| `predictions/<sample_id>.json` | `src/algorithm/run_batch.py` |
| `predictions/errors.log`, `evaluation/evaluator.log` | mẫu bị loại kèm mã lỗi Baseline (file trống = không có lỗi) |
| `evaluation/results.csv` | `src/evaluator/evaluate.py` — 3 cột filename (file .csv của mẫu), label_goc, label_du_doan |
| `evaluation/metrics.json`, `confusion_matrix.png`, `accuracy_vs_snr.png` | `src/evaluator/evaluate.py` |
| `figures/fig_T0_calibration.png` | `src/algorithm/calibrate_threshold.py` |
| `figures/fig_pipeline_examples.png` | `src/algorithm/plot_examples.py` |
| `figures/fig_dataset_overview.png` | `src/data_generator/baseline/plot_dataset_overview.py` — 20 ô spectrogram (1 ô/mẫu), drone trên / chim dưới |

Tất cả tạo lại bằng `./run_all.sh` (seed cố định).
