# Bộ advanced `hard_100pts` dạng `.npy` (100 mẫu) — thiết kế ngắn

Ngày: 2026-12-18 · Trạng thái: chờ giang duyệt

## Mục đích

Nhóm 3B đem bộ advanced `hard_100pts` đi thách đấu các nhóm khác. Giang muốn bộ này có **100 mẫu, mỗi mẫu là
1 file numpy `.npy`**, và thuật toán của nhóm đọc thẳng file `.npy`, không qua CSV nữa.

## Mục tiêu

- `generate_100pts.py` sinh **100 mẫu eval = 50 drone + 50 chim** (xáo thứ tự), mỗi mẫu 1 file
  `<sample_id>.npy`, kiểu `complex64`, shape `[1, 10000]` (1 s ở fs = 10 kHz, đúng mô tả 1 mẫu của Baseline).
- Thuật toán (`run_detection.py`, `run_batch.py`) và các script đi kèm (`evaluate.py`, `validate_dataset.py`,
  `calibrate_threshold.py`, các script vẽ hình) đọc thẳng `.npy`.
- Chạy lại `./run_advanced.sh`, cập nhật kết quả của thuật toán 3B hiện tại trên 100 mẫu (bản 20 mẫu: 70 %).

## Không làm

- Không đổi mô hình vật lý của `hard_100pts` (100 điểm phản xạ, p = 2, q = 2, mọi khoảng tham số giữ nguyên).
- Không đụng phần baseline: `data/baseline`, `data/tests` (20 mẫu CSV), kết quả baseline, T0 = 2246.1 Hz.
- Chưa nâng cấp thuật toán (bước sau, thiết kế riêng).
- Không tự upload lên Google Drive chung.

## Tuyệt đối tránh

- **Nhãn lọt vào thư mục gửi đi.** Hiện `eval/danh_sach_mau_eval.csv` có cột `class`, `rotor_freq`, mà `eval/`
  là thư mục phát cho nhóm khác → bảng này chuyển sang `tests/`.
- Làm hỏng đường đọc CSV: thuật toán vẫn phải chạy được CSV baseline và CSV của nhóm khác.

## Các cách đã cân nhắc

| Cách | Được | Mất |
|---|---|---|
| 1 file `.npz` chứa cả 100 mẫu | gửi 1 file, fs nằm trong file | chạy 1 mẫu phải chỉ thêm sample_id; khác kiểu "1 file = 1 mẫu" của Baseline |
| **100 file `.npy` — giang chọn (2026-12-18)** | đúng mô tả 1 mẫu của Baseline (`[1, N]` complex64), giữ kiểu "1 file = 1 mẫu", sample_id = tên file | `.npy` không chứa fs → cần quy ước / file mô tả đi kèm |
| Giữ CSV | không phải sửa code | 100 mẫu ≈ 33 MB (numpy ≈ 8 MB); giang không muốn qua CSV |

## Thiết kế

**Thư mục gửi đi** `data/advanced/hard_100pts/eval/`:
- 100 file `STR_20261216_101.npy … STR_20261216_200.npy`.
- `manifest.json`: `fs_hz` = 10000, `dtype` = complex64, `shape` = [1, 10000], `fc_hz` = 5.8e9, `duration_s` = 1,
  số mẫu, danh sách sample_id. **Không có nhãn.**
- `README.md` ngắn: định dạng, cách đọc (`np.load(f)`), vì sao mô phỏng là thực tế (README chung của môn yêu cầu
  với dữ liệu thách đấu).

**Thư mục giữ lại để chấm** `data/advanced/hard_100pts/tests/`: 100 file `<sample_id>_gt.json` (như cũ)
+ `danh_sach_mau_eval.csv` (bảng tóm tắt có nhãn, chuyển từ `eval/` sang).

**Tập train** `data/advanced/hard_100pts/train/`: 100 mẫu `.npy` (mã 601–700, seed 1216 giữ nguyên), không commit.
Nội dung trùng từng bit bản CSV cũ nên T0 dò lại phải ra đúng 410.2 Hz như trước → dùng làm phép kiểm tra.

**Tập eval**: seed 20261216 giữ nguyên, `n_samples_per_class_eval` 10 → 50, mã 101–200. 100 mẫu này là mẫu mới
(20 mẫu cũ không còn).

**Đọc `.npy`** (thêm vào `cuas_common.load_sample`, dùng chung cho mọi script):
- `np.load(..., allow_pickle=False)` để mở file của nhóm khác an toàn.
- Nhận shape `[1, N]` hoặc `[N]`, kiểu số phức (I + jQ).
- fs: tùy chọn `--fs` nếu có → không thì `manifest.json` cùng thư mục → không thì 10 kHz.
- Lỗi theo mã Baseline: sai shape / không phải số phức / N < 128 → `invalid_tensor_shape`;
  NaN/Inf → `corrupted_data_nan`.

**Dọn và cập nhật**:
- Xóa 20 file CSV advanced cũ khỏi repo, sinh lại `artifacts/advanced/hard_100pts/`.
- Tài liệu: `docs/data-model-advanced.md`, `data/advanced/README.md`, `src/data_generator/advanced/README.md`,
  `docs/interface.md`, `src/algorithm/README.md`, `configs/project.yaml` (lệnh generator advanced đang là TODO),
  thêm `logs/work/worklog-2026-12-18.md` và 1 dòng `AI_USAGE.md`.

## Để người làm tự quyết

Tên hàm, cách in log, bố cục hình tổng quan khi có 100 ô.
