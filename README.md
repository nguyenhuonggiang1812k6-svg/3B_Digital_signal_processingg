# DSP Challenge — Team Repository Template

This repository stores all source code, data, documents, and evidence of the team’s work.

## Getting started

1. Rename the repository using your team/topic identifier.
2. Fill in [GROUP_INFO.md](GROUP_INFO.md).
3. Read [docs/interface.md](docs/interface.md) and complete your interface specification.
4. Update [configs/project.yaml](configs/project.yaml).
5. Put source code in src/, data in data/, reports in reports/, and slides in slides/.
6. Keep the work log up to date in logs/.

## Repository structure

```text
.
├── GROUP_INFO.md                 # Team and topic information
├── AI_USAGE.md                   # AI usage declaration
├── README.md
├── configs/                      # Run configuration and interface version
├── docs/                         # Model, interface, and usage documentation
├── src/
│   ├── data_generator/           # Baseline and advanced data generators
│   ├── algorithm/                # Baseline and advanced algorithms
│   └── evaluator/                # Metrics, evaluator, and validator
├── data/
│   ├── baseline/                 # Public baseline data
│   ├── advanced/                 # Team-generated advanced data
│   └── tests/                    # Test data and test cases
├── reports/                      # Technical report and appendices
├── slides/                       # Presentation slides
├── logs/
│   ├── meetings/                 # Meeting minutes
│   └── work/                     # Work logs
└── artifacts/                    # Run results, plots, demos, and evidence
```

## Challenge data for other teams

Challenge datasets must be uploaded to the shared [Google Drive folder](https://drive.google.com/drive/folders/1ITuDtuFODzus5bAaQVihR5sXhCHIapS5?usp=sharing).

Inside that shared folder, use the following structure:

```text
Projects/
└── Project-1/
    ├── Team-01/
    ├── Team-02/
    ├── Team-03/
    └── ...
```

Each team must:

1. Create one folder named `Team-xx` inside `Projects/Project-1/`.
2. Upload its challenge datasets into that team folder.
3. Keep the folder name consistent with the team ID in `GROUP_INFO.md`.
4. Include a short `README.md` or `manifest` describing each dataset, its configuration, its expected format, and the reason why the simulated cases are realistic.
5. Do not upload passwords, tokens, personal data, or unrelated files.

The repository should contain the generator and documentation for the challenge data; the shared Drive folder stores the data files used to challenge the other teams.

## Important rules

- Do not commit passwords, tokens, personal data, or local environment files.
- Every important simulated dataset must have a description and justification in the documentation.
- Commits do not replace work logs. Logs should record what was tried, what happened, and what decisions were made.
- Every component must include instructions for reproducing its results.
- Ask the instructor before using Git LFS or external storage for large files.

## Minimum run commands

Fill in the team’s actual commands here:

```bash
# Install the environment
python -m pip install -r requirements.txt

# Generate baseline data (eval 20 mẫu đã có sẵn trong data/baseline + data/tests; train: data/train)
python src/data_generator/baseline/generate_baseline.py --split eval
python src/data_generator/baseline/generate_baseline.py --split train

# Generate advanced data (bộ hard_100pts: drone + chim 100 điểm phản xạ, 100 mẫu .npy → data/advanced/hard_100pts)
python src/data_generator/advanced/generate_100pts.py --split eval
python src/data_generator/advanced/generate_100pts.py --split train

# Run the algorithm
python src/algorithm/calibrate_threshold.py          # tìm ngưỡng T0
python src/algorithm/run_detection.py --input data/baseline/STR_20261208_001.csv \
       --config configs/stft_hanning_128.json --output artifacts/predictions/STR_20261208_001.json
python src/algorithm/run_batch.py                    # cả thư mục (--data-dir <thư mục CSV của nhóm khác>)

# Run the evaluator
python src/evaluator/evaluate.py                     # → artifacts/evaluation/results.csv, metrics.json, ROC–AUC
```

Hoặc chạy tất cả: `./run_all.sh` (≈ 25 giây). Bộ advanced: `./run_advanced.sh` (≈ 85 giây, không đụng tới kết quả baseline).
Test: `python -m pytest tests -q`.

## Bộ advanced `hard_100pts`

Bộ dữ liệu đem đi thách đấu các nhóm khác: **100 mẫu (50 drone + 50 chim), mỗi mẫu 1 file `.npy`** (complex64
`[1, 10000]`, fs = 10 kHz ghi trong `manifest.json`), thuật toán đọc thẳng `.npy`. Drone và chim đều 100 điểm phản xạ,
mọi khoảng tham số giữ đúng Baseline; 12 điểm/lá drone dồn về gốc, mũi lá phản xạ yếu → mép micro-Doppler chìm vào nhiễu.
Thuật toán 3B giữ nguyên (T0 = 2246.1 Hz) đúng **58 %** (drone 8/50, chim 50/50), ROC–AUC 0.908; dò lại T0 trên train
của bộ này (410 Hz) được 88 %. Gửi nhóm khác: chỉ [data/advanced/hard_100pts/eval/](data/advanced/hard_100pts/eval/)
(không có nhãn); kết quả: `artifacts/advanced/hard_100pts/`, chi tiết: [docs/data-model-advanced.md](docs/data-model-advanced.md).

## Baseline v1.0 (3 nhóm thống nhất)

Radar CW, fc = 5.8 GHz, **fs = 10 kHz** (Baseline.xlsx ghi 100 kHz; nhóm 3B đổi sang 10 kHz ngày 2026-12-09 —
I/Q phức nên dải Doppler ±5 kHz, đủ chứa Doppler lớn nhất ≈ 4.4 kHz), UAV 4 cánh bay thẳng đều (9 điểm: thân + 8 mũi lá), chim 2 cánh vỗ 5 Hz (15–45°, 5–9 điểm),
nhiễu Gauss, clutter 0, STFT Hann / nperseg 128 / noverlap 96 / hop 32 / nfft 256.
Quy trình: STFT → micro-Doppler → bandwidth B → B > T0 ? drone : chim.
Đầu vào mỗi mẫu: **1 file CSV** tín hiệu (3 cột `t_s, I, Q`), đưa thẳng vào thuật toán, không cần file JSON
(nhãn thật + SNR nằm trong `data/tests/<id>_gt.json`, chỉ evaluator đọc). Bộ dữ liệu đánh giá 20 mẫu
(10 drone + 10 chim) có sẵn trong [data/baseline/](data/baseline/) (nhãn thật ở [data/tests/](data/tests/)); danh sách mẫu ở
[data/baseline/danh_sach_mau_eval.csv](data/baseline/danh_sach_mau_eval.csv), hình tổng quan ở
[artifacts/figures/fig_dataset_overview.png](artifacts/figures/fig_dataset_overview.png).
Kết quả hiện tại: đúng 20/20 mẫu (Acc 100 %), T0 = 2246.1 Hz, ROC–AUC = 1.000 (mọi T0 trong 391–4648 Hz đều đúng 100 %),
f_rot sai < 0.1 Hz cả 10 drone — chi tiết ở [src/evaluator/README.md](src/evaluator/README.md).
Các tham số Baseline.xlsx chưa ghi (thời lượng, tốc độ rotor, chiều dài lá, ...) đã được 3 nhóm chốt bổ sung ngày 2026-12-08.
Chi tiết toàn bộ tham số: [docs/data-model.md](docs/data-model.md).
