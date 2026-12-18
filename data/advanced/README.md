# Advanced data

## `hard_100pts/` — drone và chim đều 100 điểm phản xạ (nhóm 3B, 2026-12-16; 100 mẫu `.npy` từ 2026-12-18)

| Thư mục | Nội dung |
|---|---|
| `hard_100pts/eval/` | **100 file `STR_20261216_101…200.npy`** (complex64 `[1, 10000]` = I + jQ, 1 s ở fs = 10 kHz) + `manifest.json` (fs, fc, dtype, shape, danh sách mẫu) + `README.md` cho nhóm khác. **Không có nhãn** |
| `hard_100pts/tests/` | nhãn thật `<sample_id>_gt.json` (lớp, SNR, f_rot, số điểm phản xạ, cách bố trí điểm lá) + `danh_sach_mau_eval.csv` (bảng tóm tắt có nhãn) — chỉ evaluator đọc |
| `hard_100pts/train/` | 100 mẫu `.npy` (601–700) để dò T0 — **không commit**, tạo lại bằng `./run_advanced.sh` |

- **Cấu hình:** [`configs/advanced_100pts_hard_generator.json`](../../configs/advanced_100pts_hard_generator.json), generator
  [`src/data_generator/advanced/generate_100pts.py`](../../src/data_generator/advanced/generate_100pts.py).
- **Định dạng:** mỗi mẫu 1 file `.npy` (đọc bằng `np.load`), không qua CSV; 50 drone + 50 chim, xáo thứ tự, seed 20261216.
  Thuật toán chạy thẳng trên thư mục `eval/` (`run_batch.py --data-dir data/advanced/hard_100pts/eval`).
- **Khác baseline:** 100 điểm phản xạ mỗi mẫu; 12 điểm/lá drone dồn về gốc lá, biên độ giảm dần ra mũi lá
  (tổng biên độ mỗi lá vẫn 0.25). Mọi khoảng tham số khác giữ đúng Baseline v1.0 + phần 3 nhóm chốt.
- **Vì sao thực tế:** gốc lá dày, gắn với moay-ơ và động cơ kim loại nên phản xạ mạnh; mũi lá mỏng, nhựa/composite nên yếu.
- **Kết quả thuật toán 3B (giữ nguyên, T0 = 2246.1 Hz):** 58 % (drone 8/50, chim 50/50), ROC–AUC 0.908; dò lại T0 trên
  train của bộ này (410.2 Hz) được 88 %; không T0 nào vượt 88 %.

**Phát cho nhóm khác: chỉ thư mục `eval/`** (≈ 7.9 MB). Nhãn ở `tests/` giữ lại để chấm. Từ 2026-12-18 bảng
`danh_sach_mau_eval.csv` (có cột nhãn) nằm ở `tests/`; bản CSV trước để bảng này ngay trong `eval/`.

Chi tiết: [docs/data-model-advanced.md](../../docs/data-model-advanced.md).
