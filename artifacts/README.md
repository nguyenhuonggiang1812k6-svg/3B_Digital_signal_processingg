# Artifacts

| Đường dẫn | Sinh bởi |
|---|---|
| `predictions/<sample_id>.json` | `src/algorithm/run_batch.py` |
| `predictions/errors.log`, `evaluation/evaluator.log` | mẫu bị loại kèm mã lỗi Baseline (file trống = không có lỗi) |
| `evaluation/results.csv` | `src/evaluator/evaluate.py` — 3 cột filename (file .csv của mẫu), label_goc, label_du_doan |
| `evaluation/metrics.json`, `confusion_matrix.png`, `accuracy_vs_snr.png` | `src/evaluator/evaluate.py` |
| `evaluation/roc_curve.csv`, `roc_auc.png` | `src/evaluator/evaluate.py` — ROC–AUC: mỗi dòng CSV = 1 ngưỡng T0 → TP, FP, TN, FN, TPR, FPR, Accuracy; hình = đường ROC, kết quả theo từng T0, B từng mẫu |
| `figures/fig_T0_calibration.png` | `src/algorithm/calibrate_threshold.py` |
| `figures/fig_pipeline_examples.png` | `src/algorithm/plot_examples.py` — 1 drone + 1 chim × 4 bước: STFT thô, micro-Doppler, phổ TB → B, vạch phổ → f_rot (drone) / micro-Doppler cánh so với lý thuyết (chim) |
| `figures/fig_dataset_overview.png` | `src/data_generator/baseline/plot_dataset_overview.py` — 20 ô spectrogram (1 ô/mẫu), drone trên / chim dưới |

Tất cả tạo lại bằng `./run_all.sh` (seed cố định).

## `advanced/hard_100pts/` — bộ advanced 100 điểm phản xạ (tạo bằng `./run_advanced.sh`)

| Đường dẫn | Nội dung |
|---|---|
| `predictions/`, `evaluation/` | thuật toán 3B giữ nguyên (`configs/stft_hanning_128.json`, T0 = 2246.1 Hz): Acc 70 %, ROC–AUC 0.925 |
| `config_T0_retuned.json`, `predictions_T0_retuned/`, `evaluation_T0_retuned/` | T0 dò lại trên train của bộ này (410.2 Hz): Acc 85 % — config chung không bị ghi đè |
| `figures/fig_dataset_overview.png` | 20 ô spectrogram của bộ advanced |
| `figures/fig_pipeline_examples.png`, `figures/fig_pipeline_drone_bi_bo_sot.png` | pipeline cho mẫu SNR cao nhất mỗi lớp; drone SNR 15 dB bị nhận thành chim (114) |
| `figures/fig_T0_calibration.png` | dò T0 trên train của bộ advanced |
| `fig_so_sanh_voi_baseline.png`, `bang_ket_qua_tung_mau.csv` | B theo SNR: baseline vs advanced; bảng từng mẫu |
