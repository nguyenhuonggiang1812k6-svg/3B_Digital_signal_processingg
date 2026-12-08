# Data generator

| Thư mục | Nội dung |
|---|---|
| `baseline/generate_baseline.py` | Sinh I/Q radar CW cho UAV 4 rotor (9 điểm: thân + 8 mũi lá) và chim (5/7/9 điểm) theo Baseline v1.0 (cấu hình `configs/baseline_generator.json`) |
| `advanced/` | **Trống** — Baseline chưa định nghĩa mô hình advanced |

```bash
python src/data_generator/baseline/generate_baseline.py --split eval   # seed 2026, STR_..._001–100 (50 uav + 50 bird)
python src/data_generator/baseline/generate_baseline.py --split train  # seed 1125, STR_..._501–600
```
Mô hình và bảng tham số (cái nào từ Baseline.xlsx v1.0, cái nào là phần bổ sung 3 nhóm chốt 2026-12-08): xem `docs/data-model.md`.
