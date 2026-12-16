# Advanced data

## `hard_100pts/` — drone và chim đều 100 điểm phản xạ (nhóm 3B, 2026-12-16)

| Thư mục | Nội dung |
|---|---|
| `hard_100pts/eval/` | 20 file `STR_20261216_101…120.csv` (3 cột `t_s, I, Q`, 10 000 dòng = 1 s ở fs = 10 kHz) + `danh_sach_mau_eval.csv` |
| `hard_100pts/tests/` | nhãn thật `<sample_id>_gt.json` (lớp, SNR, f_rot, số điểm phản xạ, cách bố trí điểm lá) — chỉ evaluator đọc |
| `hard_100pts/train/` | 100 mẫu (601–700) để dò T0 — **không commit**, tạo lại bằng `./run_advanced.sh` |

- **Cấu hình:** [`configs/advanced_100pts_hard_generator.json`](../../configs/advanced_100pts_hard_generator.json), generator
  [`src/data_generator/advanced/generate_100pts.py`](../../src/data_generator/advanced/generate_100pts.py).
- **Định dạng:** giống hệt bộ baseline (CSV `t_s, I, Q` → complex64 [1, N]); thuật toán chạy thẳng trên thư mục `eval/`.
- **Khác baseline:** 100 điểm phản xạ mỗi mẫu; 12 điểm/lá drone dồn về gốc lá, biên độ giảm dần ra mũi lá
  (tổng biên độ mỗi lá vẫn 0.25). Mọi khoảng tham số khác giữ đúng Baseline v1.0 + phần 3 nhóm chốt.
- **Vì sao thực tế:** gốc lá dày, gắn với moay-ơ và động cơ kim loại nên phản xạ mạnh; mũi lá mỏng, nhựa/composite nên yếu.
- **Kết quả thuật toán 3B (giữ nguyên, T0 = 2246.1 Hz):** 70 % (drone 4/10, chim 10/10), ROC–AUC 0.925; không T0 nào vượt 85 %.

Chi tiết: [docs/data-model-advanced.md](../../docs/data-model-advanced.md). Phát cho nhóm khác: chỉ thư mục `eval/`
(nhãn ở `tests/` giữ lại để chấm).
