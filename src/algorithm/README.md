# Algorithms — baseline: STFT → micro-Doppler → bandwidth → T0

```
x[n] ─► STFT Hann 128/96/256 ─► f_body (đỉnh phổ TB, tinh chỉnh FFT dài)
     ─► y[n] = HPF₅₀Hz{ x[n]·e^{-j2π f_body n/fs} }        (micro-Doppler: bỏ thân)
     ─► P̄(f) = mean_t |STFT(y)|²  ─► B = f_max − f_min {P̄ > median + 3 dB}
     ─► B > T0 → uav | bird      ─► (uav) f_rot = tần số dao động năng lượng |f|>1 kHz / N_b
```

| File | Vai trò |
|---|---|
| `cuas_detector.py` | lõi thuật toán (`detect()`) |
| `run_detection.py` | CLI chuẩn Baseline (`--input --config --output`, exit code); `--input` nhận thẳng file `.csv` (t_s, I, Q) hoặc `.json` |
| `run_batch.py` | chạy mọi file `.csv` trong 1 thư mục → `artifacts/predictions/` (dùng được cho CSV của nhóm khác) |
| `calibrate_threshold.py` | dò T0 trên `data/train` → ghi vào `configs/stft_hanning_128.json` |
| `plot_examples.py` | hình minh họa → `artifacts/figures/fig_pipeline_examples.png` |

Tham số thuật toán (khối `detector`, do nhóm 3B tự chọn, Baseline không quy định):

| Biến | Ý nghĩa | Đơn vị | Giá trị |
|---|---|---|---|
| `body_highpass_hz` | cắt HPF khử thân sau khi dịch về 0 Hz | Hz | 50 |
| `highpass_order` | bậc Butterworth (lọc 2 chiều) | – | 4 |
| `bw_threshold_db` | mức trên sàn nhiễu để tính B | dB | 3 |
| `T0_hz` | ngưỡng bandwidth | Hz | 3710.9 (dò trên train) |
| `rotor_band_guard_hz` | chỉ lấy năng lượng |f|>guard để đo chu kỳ quay | Hz | 1000 |
| `rotor_search_hz` | dải tìm tần số dao động N_b·f_rot | Hz | 20–600 |
| `n_blades_per_rotor` | số lá/rotor để đổi N_b·f_rot → f_rot | lá | 2 (bổ sung đã chốt, khớp generator) |
