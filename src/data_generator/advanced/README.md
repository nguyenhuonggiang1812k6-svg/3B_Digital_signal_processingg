# Advanced generator

| File | Nội dung |
|---|---|
| `generate_100pts.py` | Sinh bộ `hard_100pts`: drone 100 điểm (4 động cơ + 4 rotor × 2 lá × 12 điểm, dồn về gốc lá, mũi lá phản xạ yếu) và chim 100 điểm (đầu, đuôi + 2 cánh × 49 điểm). Dùng lại hình học / echo / nhiễu của `baseline/generate_baseline.py` (file đó giữ nguyên). |
| `plot_compare_baseline.py` | Hình so sánh B theo SNR giữa bộ baseline và `hard_100pts` + bảng kết quả từng mẫu |

```bash
python src/data_generator/advanced/generate_100pts.py --split eval    # data/advanced/hard_100pts/eval + tests
python src/data_generator/advanced/generate_100pts.py --split train   # data/advanced/hard_100pts/train (không commit)
./run_advanced.sh                                                     # sinh + chạy đủ pipeline → artifacts/advanced/hard_100pts
```

Cấu hình: `configs/advanced_100pts_hard_generator.json` (`blade_radius_power` = 2, `blade_amp_taper_power` = 2;
đặt 1 và 0 → 100 điểm rải đều). Mô hình, lý do và kết quả: [docs/data-model-advanced.md](../../docs/data-model-advanced.md).
