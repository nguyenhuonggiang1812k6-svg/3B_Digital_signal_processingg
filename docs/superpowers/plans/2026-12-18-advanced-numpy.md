# Bộ advanced `hard_100pts` dạng `.npy` — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generator advanced sinh 100 mẫu thách đấu, mỗi mẫu 1 file `.npy`; thuật toán và các script đọc thẳng `.npy`.

**Architecture:** Thêm đường đọc `.npy` vào `src/common/cuas_common.py` (một chỗ, mọi script dùng chung qua
`load_sample`, `list_signal_files`, `signal_path_for`); `generate_100pts.py` ghi `.npy` + `manifest.json` thay CSV;
các CLI thêm `--fs`; sinh lại dữ liệu + kết quả bằng `./run_advanced.sh`.

**Tech Stack:** Python ≥ 3.10, numpy, scipy, matplotlib, pytest (thêm vào `requirements.txt`).

**Spec:** `docs/superpowers/specs/2026-12-18-advanced-numpy-design.md`

## Global Constraints

- Mỗi mẫu: `STR_20261216_XXX.npy`, `complex64`, shape `[1, 10000]` (1 s ở fs = 10 kHz), I + jQ.
- Eval: 50 drone + 50 chim (xáo thứ tự), seed 20261216, mã 101–200. Train: 50 + 50, seed 1216, mã 601–700, không commit.
- Thư mục gửi đi `data/advanced/hard_100pts/eval/` chỉ gồm 100 `.npy` + `manifest.json` + `README.md`, **không có nhãn**.
  Nhãn: `tests/<sid>_gt.json` + `tests/danh_sach_mau_eval.csv`.
- Đọc `.npy` bằng `np.load(..., allow_pickle=False)`; nhận `[1, N]` hoặc `[N]`, số phức.
- fs của `.npy`: `--fs` nếu có → `fs_hz` trong `manifest.json` cùng thư mục → 10 kHz (`DATA_FS_HZ`).
- Mã lỗi: sai shape / không phải số phức / N < 128 / không đọc được → `invalid_tensor_shape`; NaN/Inf → `corrupted_data_nan`.
- Không đổi mô hình vật lý `hard_100pts` (100 điểm, p = 2, q = 2). Không đụng baseline: `data/baseline`, `data/tests`,
  `artifacts/{predictions,evaluation,figures}`, `configs/stft_hanning_128.json` (T0 = 2246.1 Hz).
- Đường đọc CSV giữ nguyên hành vi (baseline + CSV nhóm khác).
- Tài liệu, chú thích, commit message bằng tiếng Việt như phần còn lại của repo. **Không push.**
- Môi trường: `python -m pip install -r requirements.txt`; test: `python -m pytest tests -q`.

## Review Focus

1. **File cũ còn sót trên máy giang** (20 CSV + `danh_sach_mau_eval.csv` có nhãn trong `eval/`, 100 CSV trong `train/`):
   sinh lại phải để `eval/` chỉ còn `.npy` + manifest + README, `train/` không có 2 file cùng mã → test ở Task 2.
2. **`.npy` của nhóm khác lưu I/Q dạng số thực** (`[N, 2]`, `[2, N]`) hoặc `complex128`, `[N]`: số thực bị từ chối
   rõ ràng (`invalid_tensor_shape`, không traceback); `complex128` và `[N]` được nhận → test ở Task 1.
3. **`.npy` của nhóm khác ở fs = 100 kHz, không có manifest**: `--fs 100000` phải chạy được (kèm cảnh báo fs ≠ fs lúc
   dò T0 sẵn có) → test ở Task 1 (`load_sample`) và Task 3 (CLI).
4. **`.npy` chứa object/pickle**: bị từ chối, không chạy code trong file → test ở Task 1.
5. **Thư mục có `manifest.json`, `README.md`, `danh_sach_mau_*.csv`**: không bị coi là mẫu → test ở Task 1.

---

### Task 1: Đọc `.npy` trong `cuas_common`

**Files:**
- Modify: `src/common/cuas_common.py` (docstring đầu file; thêm hàm sau `load_tensor_csv`; `load_sample`; thay `list_signal_csvs`)
- Modify (chỉ đổi tên import): `src/algorithm/run_batch.py`, `src/algorithm/calibrate_threshold.py`, `src/evaluator/validate_dataset.py`
- Modify: `requirements.txt` (thêm `pytest>=7`)
- Create: `tests/conftest.py` (thêm `src/` vào `sys.path`), `tests/test_npy_io.py`

**Interfaces:**
- Produces:
  - `MANIFEST_NAME = "manifest.json"`
  - `read_iq_npy(path) -> np.ndarray` — complex64 shape `[1, N]`, đã kiểm tra.
  - `manifest_fs(folder) -> float | None` — `fs_hz` của `<folder>/manifest.json`; không có file/khóa → `None`;
    `fs_hz` không phải số > 0 → `BaselineError("out_of_range_parameter")`.
  - `load_sample(input_path, gt_path=None, fs=None) -> (meta, x)` — thêm nhánh `.npy`
    (`meta = {"sample_id": stem, "fs": ..., "snr_db": None, "input": "npy (fs từ --fs | manifest.json | mặc định 10 kHz)"}`);
    nhánh `.csv`: nếu `fs` có và lệch fs đo từ `t_s` > 1 % → `out_of_range_parameter`. Đuôi khác → `invalid_tensor_shape`.
  - `list_signal_files(folder) -> list[Path]` — `.npy` + `.csv` (bỏ `danh_sach_mau_*`), sắp theo tên. Xóa `list_signal_csvs`.
  - `signal_path_for(data_dir, sid) -> Path` — `<sid>.npy` nếu có, không thì `<sid>.csv` nếu có, không thì `FileNotFoundError`.

- [ ] **Step 1: Viết test** `tests/test_npy_io.py` (dùng `tmp_path`, `np.save`):

```python
def test_read_iq_npy_roundtrip(tmp_path):            # complex64 [1, 1000] → giống hệt, dtype complex64, shape (1, 1000)
def test_read_iq_npy_accepts_1d_complex128(tmp_path):  # [1000] complex128 → complex64 (1, 1000)
@pytest.mark.parametrize("arr", [np.zeros((1000, 2)), np.zeros((2, 1000)), np.zeros((2, 1000), np.complex64),
                                 np.zeros((1, 100), np.complex64), np.zeros((1, 10, 100), np.complex64)])
def test_read_iq_npy_rejects_bad_shape_or_real(tmp_path, arr):   # BaselineError, .code == "invalid_tensor_shape"
def test_read_iq_npy_rejects_pickled_object(tmp_path):  # np.save(p, np.array([{"a": 1}], dtype=object), allow_pickle=True)
                                                        # → code "invalid_tensor_shape"
def test_read_iq_npy_rejects_nan(tmp_path):             # 1 phần tử NaN → code "corrupted_data_nan"
def test_load_sample_npy_fs_priority(tmp_path):         # không manifest → meta["fs"] == 10000.0;
                                                        # manifest {"fs_hz": 20000} → 20000.0; thêm fs=100000 → 100000.0
def test_load_sample_npy_gt_mismatch(tmp_path):         # gt sample_id khác tên file → code "mismatch_id"
def test_load_sample_csv_fs_check():                    # data/baseline/STR_20261208_001.csv: fs=10000 → ok, fs=100000 → "out_of_range_parameter"
def test_list_signal_files(tmp_path):                   # a.npy, b.csv, danh_sach_mau_eval.csv, manifest.json, README.md → [a.npy, b.csv]
def test_signal_path_for(tmp_path):                     # có cả .npy lẫn .csv → .npy; chỉ .csv → .csv; không có → FileNotFoundError
```

- [ ] **Step 2: Chạy, phải FAIL** — `python -m pytest tests/test_npy_io.py -q` → ImportError `read_iq_npy`.
- [ ] **Step 3: Cài đặt** các hàm ở khối Interfaces. `np.load` lỗi (`ValueError`, `OSError`, `EOFError`) → `invalid_tensor_shape`.
  Đổi `list_signal_csvs` → `list_signal_files` ở 3 file import.
- [ ] **Step 4: Chạy, phải PASS** — `python -m pytest tests/test_npy_io.py -q`.
- [ ] **Step 5: Commit** — `Đọc thẳng file .npy (complex64 [1, N]) trong cuas_common, fs lấy từ --fs / manifest.json / 10 kHz`.

### Task 2: Generator ghi `.npy` + `manifest.json`, 100 mẫu eval

**Files:**
- Modify: `src/data_generator/advanced/generate_100pts.py`, `configs/advanced_100pts_hard_generator.json`
  (`n_samples_per_class_eval`: 10 → 50; cập nhật `_comment` nếu nhắc CSV / 20 mẫu)
- Modify: `src/data_generator/advanced/README.md`, `src/data_generator/README.md` (dòng advanced)
- Create: `data/advanced/hard_100pts/eval/README.md` (README cho nhóm khác), `tests/test_generate_100pts.py`

**Interfaces:**
- Consumes: `read_iq_npy`, `MANIFEST_NAME` (Task 1).
- Produces: `generate(cfg, split, data_dir, gt_dir, start_index)` (giữ chữ ký) ghi `<data_dir>/<sid>.npy` (`np.save`),
  `<data_dir>/manifest.json`, `<gt_dir>/<sid>_gt.json`, `<gt_dir>/danh_sach_mau_<split>.csv` (cột `file` = `<sid>.npy`);
  trước khi ghi, xóa `<data_dir>/STR_20261216_*.csv` và `<data_dir>/danh_sach_mau_<split>.csv` cũ, in số file đã xóa.
  `manifest.json` = `{"dataset": "hard_100pts", "team": "3B", "split", "format": "npy", "dtype": "complex64",
  "shape": [1, N], "fs_hz", "fc_hz", "duration_s", "n_samples", "sample_ids", "signal": "I + jQ ...",
  "labels": "không có trong thư mục này"}` — không có timestamp (sinh lại phải trùng từng byte).

- [ ] **Step 1: Viết test** `tests/test_generate_100pts.py`: đọc config thật, đặt `n_samples_per_class_eval = 2`,
  đặt sẵn `eval/STR_20261216_101.csv` và `eval/danh_sach_mau_eval.csv` cũ, gọi `generate(cfg, "eval", tmp/eval, tmp/tests, 101)`:

```python
assert sorted(p.name for p in (tmp / "eval").iterdir()) == ["STR_20261216_101.npy", ..., "STR_20261216_104.npy", "manifest.json"]
assert read_iq_npy(tmp / "eval" / "STR_20261216_101.npy").shape == (1, 10000)
assert man["fs_hz"] == 10000.0 and man["sample_ids"] == [f"STR_20261216_{i}" for i in range(101, 105)]
assert "uav" not in man_text and "bird" not in man_text            # manifest không lộ nhãn
assert (tmp / "tests" / "danh_sach_mau_eval.csv").exists() and len(list((tmp / "tests").glob("*_gt.json"))) == 4
assert sorted(gt["class"] for gt in gts) == ["bird", "bird", "uav", "uav"]
```

  Thêm `test_generate_is_deterministic`: sinh 2 lần vào 2 thư mục → các file `.npy` và `manifest.json` trùng từng byte.
- [ ] **Step 2: Chạy, phải FAIL** — `python -m pytest tests/test_generate_100pts.py -q` (generator còn ghi CSV).
- [ ] **Step 3: Cài đặt** theo khối Interfaces; cập nhật docstring đầu file (đầu ra `.npy`, 100 mẫu, mã 101–200).
  `eval/README.md` cho nhóm khác: bộ dữ liệu là gì, định dạng + đoạn code đọc (`np.load(f)` → complex64 `[1, 10000]`),
  fs/fc/thời lượng, việc cần làm (phân loại `uav`/`bird` từng `sample_id`), vì sao mô phỏng là thực tế
  (lấy từ `docs/data-model-advanced.md` §2), nhãn được nhóm 3B giữ lại để chấm.
- [ ] **Step 4: Chạy, phải PASS** — `python -m pytest tests -q`.
- [ ] **Step 5: Commit** — `Generator advanced ghi .npy + manifest.json, 100 mẫu eval, bảng tóm tắt có nhãn chuyển sang tests/`.

### Task 3: Thuật toán và các script đọc `.npy`

**Files:**
- Modify: `src/algorithm/run_detection.py` (`--fs`, `run_one(input_path, cfg, out_path=None, fs=None)`, docstring),
  `src/algorithm/run_batch.py` (`--fs`, docstring), `src/evaluator/evaluate.py` (`signal_path_for` trong khối `try`,
  cột `filename` = tên file thật), `src/evaluator/validate_dataset.py` (docstring), `src/algorithm/calibrate_threshold.py`
  (thông báo lỗi), `src/algorithm/plot_examples.py`, `src/data_generator/baseline/plot_dataset_overview.py`
  (`signal_path_for`; tiêu đề bỏ chữ "CSV"), `src/data_generator/advanced/plot_compare_baseline.py` (tiêu đề ghi số mẫu
  thật của từng bộ thay "20 mẫu"), `run_advanced.sh` (hình tổng quan `--ncol 10`)
- Modify docs: `docs/interface.md` (§2 đầu vào `.npy`, §4 `--fs`, §5 ghi thay đổi 2026-12-18), `src/algorithm/README.md`,
  `docs/usage.md` (lệnh advanced, `python -m pytest tests -q`), `configs/project.yaml` (`advanced_generator_command`)
- Create: `tests/test_cli_npy.py`

**Interfaces:**
- Consumes: `load_sample(..., fs=)`, `list_signal_files`, `signal_path_for` (Task 1).
- Produces: CLI `run_detection.py --input <.csv|.npy|.json> --config --output [--fs HZ]`,
  `run_batch.py --data-dir --config --out-dir [--fs HZ]` (exit code giữ nguyên: 0 / 2 / 3).

- [ ] **Step 1: Viết test** `tests/test_cli_npy.py` (chuyển CSV baseline sang `.npy` trong `tmp_path` bằng `read_iq_csv` + `np.save`):

```python
def test_run_detection_npy_matches_csv(tmp_path):   # STR_20261208_003 (.npy) → exit 0; predicted_class và
                                                    # micro_doppler_bandwidth_hz == artifacts/predictions/STR_20261208_003.json
def test_run_detection_bad_npy_exit3(tmp_path):     # npy số thực → 3;  file không tồn tại → 2
def test_run_detection_fs_option(tmp_path, capsys): # --fs 100000 → exit 0, stderr có "khác 10000 Hz lúc dò T0"
def test_batch_and_evaluate_npy(tmp_path):          # 001 + 003 dạng .npy + 2 _gt.json chép từ data/tests → run_batch rồi evaluate:
                                                    # results.csv cột filename kết thúc ".npy", metrics accuracy_pct == 100.0
def test_baseline_csv_unchanged(tmp_path):          # run_batch trên data/baseline → 20 mẫu, predicted_class và B
                                                    # trùng artifacts/predictions/*.json đã commit
```

- [ ] **Step 2: Chạy, phải FAIL** — `python -m pytest tests/test_cli_npy.py -q` (`--fs` chưa có, evaluate còn tìm `.csv`).
- [ ] **Step 3: Cài đặt** theo danh sách Files; cập nhật tài liệu.
- [ ] **Step 4: Chạy, phải PASS** — `python -m pytest tests -q`.
- [ ] **Step 5: Commit** — `Thuật toán, evaluator và các script đọc thẳng .npy; thêm --fs cho file .npy không có manifest`.

### Task 4: Sinh lại bộ 100 mẫu, chạy lại kết quả, cập nhật tài liệu

**Files:**
- Delete (git): `data/advanced/hard_100pts/eval/STR_20261216_101…120.csv`, `data/advanced/hard_100pts/eval/danh_sach_mau_eval.csv`
- Regenerate: `data/advanced/hard_100pts/{eval,tests}/`, `artifacts/advanced/hard_100pts/`
- Modify: `run_advanced.sh` (mã mẫu cho hình "drone bị bỏ sót"), `docs/data-model-advanced.md`, `data/advanced/README.md`,
  `README.md` (mục "Bộ advanced"), `AI_USAGE.md` (1 dòng 2026-12-18)
- Create: `logs/work/worklog-2026-12-18.md` (theo mẫu `worklog-YYYY-MM-DD.md`)

- [ ] **Step 1: Chạy** `./run_advanced.sh`. Kỳ vọng: validate `100/100 mẫu hợp lệ`; dò lại T0 ra **410.2 Hz** như trước
  (train trùng từng bit bản CSV cũ); evaluate in accuracy cho 100 mẫu.
- [ ] **Step 2: Kiểm tra gói gửi đi** — `ls data/advanced/hard_100pts/eval | grep -v '\.npy$'` chỉ ra `README.md`,
  `manifest.json`; `ls data/advanced/hard_100pts/eval/*.npy | wc -l` = 100; `grep -l '"class"' data/advanced/hard_100pts/eval/*`
  không ra gì; `du -sh data/advanced/hard_100pts/eval` ≈ 8 MB.
- [ ] **Step 3: Chọn mẫu minh họa** — drone bị bỏ sót có SNR cao nhất và chim SNR cao nhất trong
  `artifacts/advanced/hard_100pts/bang_ket_qua_tung_mau.csv`; sửa `--uav/--bird` trong `run_advanced.sh`, chạy lại dòng đó.
- [ ] **Step 4: Kiểm tra baseline không đổi** — `git diff --stat main -- data/baseline data/tests artifacts/predictions artifacts/evaluation artifacts/figures configs/stft_hanning_128.json` rỗng;
  `python -m pytest tests -q` PASS.
- [ ] **Step 5: Cập nhật tài liệu** bằng số liệu mới (accuracy, drone/chim đúng, AUC, T0 dò lại, khoảng B, MAE f_rot,
  mẫu minh họa); bỏ danh sách B từng mẫu, ghi khoảng B; ghi định dạng `.npy` và việc chuyển bảng có nhãn sang `tests/`.
- [ ] **Step 6: Commit** — `Sinh lại bộ advanced hard_100pts: 100 mẫu .npy, chạy lại kết quả, cập nhật tài liệu`.
