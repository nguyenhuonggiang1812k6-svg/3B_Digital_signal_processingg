# Advanced generator

| File | Nội dung |
|---|---|
| `generate_100pts.py` | Sinh bộ `hard_100pts`: drone 100 điểm (4 động cơ + 4 rotor × 2 lá × 12 điểm, dồn về gốc lá, mũi lá phản xạ yếu) và chim 100 điểm (đầu, đuôi + 2 cánh × 49 điểm). Dùng lại hình học / echo / nhiễu của `baseline/generate_baseline.py` (file đó giữ nguyên). **Đầu ra dạng numpy:** mỗi mẫu 1 file `<sample_id>.npy` (complex64 `[1, 10000]`) + `manifest.json` (fs, fc, danh sách mẫu, không có nhãn). |
| `plot_compare_baseline.py` | Hình so sánh B theo SNR giữa bộ baseline và `hard_100pts` + bảng kết quả từng mẫu |

```bash
python src/data_generator/advanced/generate_100pts.py --split eval    # 100 mẫu (50 drone + 50 chim): eval/ (.npy) + tests/ (nhãn)
python src/data_generator/advanced/generate_100pts.py --split train   # 100 mẫu dò T0: train/ (không commit)
./run_advanced.sh                                                     # sinh + chạy đủ pipeline → artifacts/advanced/hard_100pts
```

Cấu hình: `configs/advanced_100pts_hard_generator.json` (`blade_radius_power` = 2, `blade_amp_taper_power` = 2;
đặt 1 và 0 → 100 điểm rải đều). Mô hình, lý do và kết quả: [docs/data-model-advanced.md](../../docs/data-model-advanced.md).

| Thư mục (trong `data/advanced/hard_100pts/`) | Nội dung | Gửi nhóm khác? |
|---|---|---|
| `eval/` | 100 file `STR_20261216_101…200.npy` + `manifest.json` + `README.md` | **Có** (chỉ thư mục này) |
| `tests/` | `<sample_id>_gt.json` + `danh_sach_mau_eval.csv` (nhãn thật, SNR, f_rot, ...) | Không, giữ lại để chấm |
| `train/` | 100 file `.npy` (601–700) + nhãn, dùng để dò T0 | Không (không commit) |

Sinh lại sẽ xóa file CSV cũ của bộ này (`STR_20261216_*.csv`) và bảng `danh_sach_mau_<split>.csv` cũ trong thư mục
tín hiệu (bản trước 2026-12-18 dùng CSV và để bảng có nhãn ngay trong `eval/`). Cùng seed → file sinh ra trùng từng byte.
