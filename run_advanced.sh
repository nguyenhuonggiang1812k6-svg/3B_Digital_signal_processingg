#!/usr/bin/env bash
# Bộ advanced "hard_100pts" (drone + chim đều 100 điểm phản xạ): sinh dữ liệu + chạy đủ pipeline (≈ 85 giây).
# Không đụng tới dữ liệu / kết quả / T0 của baseline (data/baseline, data/tests, artifacts/*, configs/stft_hanning_128.json).
set -euo pipefail
cd "$(dirname "$0")"
D=data/advanced/hard_100pts
A=artifacts/advanced/hard_100pts
GEN_CFG=configs/advanced_100pts_hard_generator.json
mkdir -p "$A/figures"

python src/data_generator/advanced/generate_100pts.py --split train    # tập dò T0 (không commit)
python src/data_generator/advanced/generate_100pts.py --split eval     # 100 mẫu đánh giá (.npy + manifest.json; nhãn ở tests/)
python src/evaluator/validate_dataset.py --data-dir $D/eval --gt-dir $D/tests

# (1) Thuật toán 3B giữ nguyên: configs/stft_hanning_128.json, T0 = 2246.1 Hz (dò trên train baseline)
python src/algorithm/run_batch.py --data-dir $D/eval --out-dir $A/predictions
python src/evaluator/evaluate.py --pred-dir $A/predictions --gt-dir $D/tests --data-dir $D/eval --out-dir $A/evaluation
python src/algorithm/plot_examples.py --data-dir $D/eval --gt-dir $D/tests --gen-config $GEN_CFG \
       --out $A/figures/fig_pipeline_examples.png                       # drone + chim SNR cao nhất
python src/algorithm/plot_examples.py --data-dir $D/eval --gt-dir $D/tests --gen-config $GEN_CFG \
       --uav STR_20261216_115 --bird STR_20261216_152 \
       --out $A/figures/fig_pipeline_drone_bi_bo_sot.png                # drone SNR 18 dB bị nhận thành chim
python src/data_generator/baseline/plot_dataset_overview.py --data-dir $D/eval --gt-dir $D/tests --ncol 10 --dpi 55 \
       --out $A/figures/fig_dataset_overview.png

# (2) Dò lại T0 trên train của bộ này — ghi vào BẢN SAO config, config chung giữ nguyên
cp configs/stft_hanning_128.json $A/config_T0_retuned.json
python src/algorithm/calibrate_threshold.py --train-dir $D/train --config $A/config_T0_retuned.json \
       --fig $A/figures/fig_T0_calibration.png
python src/algorithm/run_batch.py --data-dir $D/eval --config $A/config_T0_retuned.json --out-dir $A/predictions_T0_retuned
python src/evaluator/evaluate.py --pred-dir $A/predictions_T0_retuned --gt-dir $D/tests --data-dir $D/eval \
       --out-dir $A/evaluation_T0_retuned

# (3) So sánh với baseline (dùng artifacts/predictions đã có) + bảng từng mẫu
python src/data_generator/advanced/plot_compare_baseline.py
