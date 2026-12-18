# Bộ dữ liệu thách đấu `hard_100pts` — nhóm 3B (đề tài C-UAS)

**Việc cần làm:** với mỗi mẫu, phân loại mục tiêu là **drone 4 cánh (`uav`)** hay **chim (`bird`)**, cho ra
`predicted_class` theo `sample_id` như đầu ra chuẩn Baseline v1.0. Thư mục này **không chứa nhãn**; nhãn thật do
nhóm 3B giữ lại để chấm. Vui lòng giữ nguyên tên file (`sample_id` = tên file).

## Định dạng

| | |
|---|---|
| Số mẫu | 100 file `STR_20261216_101.npy` … `STR_20261216_200.npy`, mỗi file là 1 mẫu |
| Kiểu, shape | `complex64`, `[1, 10000]` = I + jQ (biên độ tuyến tính, đã chuẩn hóa) |
| Tần số lấy mẫu | **fs = 10 kHz** (I/Q phức nên dải Doppler là ±5 kHz); cũng ghi trong `manifest.json` |
| Thời lượng | 1 s / mẫu |
| Radar | CW, fc = 5.8 GHz (λ = 5.17 cm) |
| Nhiễu | Gauss phức, SNR ngẫu nhiên trong [−5, 20] dB; không có clutter |

`manifest.json` ghi fs, fc, dtype, shape và danh sách 100 `sample_id` (không có nhãn).

Đọc dữ liệu:

```python
import json
from pathlib import Path

import numpy as np

d = Path("eval")                                                            # thư mục này
fs = json.loads((d / "manifest.json").read_text(encoding="utf-8"))["fs_hz"]  # 10000.0
for f in sorted(d.glob("STR_*.npy")):
    x = np.load(f)                  # complex64, shape (1, 10000)
    sample_id = f.stem
```

## Mô hình

Giữ nguyên Baseline v1.0 và phần bổ sung 3 nhóm chốt ngày 2026-12-08: fc = 5.8 GHz, fs = 10 kHz, 1 s/mẫu, drone
4 rotor × 2 lá, f_rot 80–130 vòng/s, lá dài 0.12 m, cánh tay đòn 0.16 m; chim vỗ cánh 5 Hz, biên độ 15–45°,
sải 1 cánh 0.25–0.40 m; mục tiêu bay thẳng đều, cự ly 100–400 m, tốc độ 5–15 m/s, SNR −5…20 dB.

Khác baseline: **mỗi mục tiêu có 100 điểm phản xạ** (Baseline dòng 32 ghi 5–9 điểm, nên đây là dữ liệu advanced).

- **Drone:** 4 điểm thân (4 động cơ) + 4 rotor × 2 lá × 12 điểm. Các điểm trên lá dồn về phía gốc lá, biên độ giảm
  dần ra mũi lá (điểm ở mũi lá bằng 1/144 điểm ở gốc). Tổng biên độ mỗi lá vẫn là 0.25 so với thân, như baseline.
- **Chim:** 2 điểm thân (đầu, đuôi) + 2 cánh × 49 điểm rải đều; tổng biên độ mỗi cánh 0.6, như baseline.

## Vì sao mô phỏng này thực tế

- Gốc lá cánh quạt dày, rộng, gắn với moay-ơ và động cơ kim loại nên phản xạ mạnh; mũi lá mỏng, hẹp, thường bằng
  nhựa hoặc composite nên phản xạ yếu. Vì vậy nhiều tâm phản xạ ở gần gốc và biên độ giảm dần ra mũi là có cơ sở.
- Thân drone là 4 động cơ ở đầu 4 cánh tay đòn, các khối kim loại lớn nhất; thân chim là đầu và đuôi.
- Tổng phản xạ của thân, lá và cánh giữ như baseline, nên "độ sáng" của mục tiêu không đổi; chỉ cách năng lượng
  phân bố dọc lá thay đổi.
- Không có aliasing: Doppler lớn nhất ≤ 578 Hz (thân) + 3 790 Hz (mũi lá) = 4 368 Hz < fs/2 = 5 kHz.

Tạo lại bộ dữ liệu: `python src/data_generator/advanced/generate_100pts.py --split eval` trong repo của nhóm 3B
(seed 20261216, sinh lại trùng từng byte).
