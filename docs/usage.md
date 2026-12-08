# Usage instructions

## Installation

```bash
python -m pip install -r requirements.txt      # numpy, scipy, matplotlib (Python ≥ 3.10)
```

## Data generation

```bash
python src/data_generator/baseline/generate_baseline.py --split eval    # data/baseline + data/tests
python src/data_generator/baseline/generate_baseline.py --split train   # data/train (dò T0)
python src/evaluator/validate_dataset.py                                # kiểm tra 4 điều kiện hợp lệ
python src/data_generator/baseline/plot_dataset_overview.py             # hình tổng quan 20 mẫu
```
Mỗi mẫu là 1 file CSV (3 cột t_s, I, Q) + 1 file JSON metadata. Dữ liệu tái lập 100 % nhờ seed
(không commit: ≈ 3.2 MB/mẫu → tập eval 20 mẫu ≈ 64 MB, tập train 100 mẫu ≈ 320 MB); bảng tóm tắt `data/baseline/danh_sach_mau_eval.csv` có commit.

## Running the algorithm

```bash
python src/algorithm/calibrate_threshold.py      # tìm T0 trên data/train, ghi vào configs/stft_hanning_128.json
python src/algorithm/run_detection.py --input data/baseline/STR_20261208_001.json \
       --config configs/stft_hanning_128.json --output artifacts/predictions/STR_20261208_001.json
python src/algorithm/run_batch.py                # chạy cả thư mục
python src/algorithm/plot_examples.py            # hình từng bước pipeline
```

## Evaluation

```bash
python src/evaluator/evaluate.py                 # → artifacts/evaluation/
```
Hoặc chạy tất cả: `./run_all.sh`.
