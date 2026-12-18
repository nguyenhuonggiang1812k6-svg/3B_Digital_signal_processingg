# AI usage declaration

Teams may use AI during development, but they must verify the results and take responsibility for the submitted work.

| Date | Tool/model | Purpose | Affected part | How the team verified it |
|---|---|---|---|---|
| 2026-12-08 | Claude (Opus 5.5) | Viết code generator, thuật toán STFT/bandwidth/T0, evaluator, tài liệu theo Baseline v1.0; đổi đầu vào sang CSV; sinh bộ 20 mẫu; rà soát repo | src/, configs/, data/, docs/, artifacts/, logs/ | Đã chạy lại run_all.sh từ đầu trên bản sạch (20/20 đúng, dữ liệu sinh lại trùng từng byte) và thử 14 kiểu file hỏng (đúng mã lỗi Baseline). Nhóm vẫn cần tự đọc hiểu code và đối chiếu lý thuyết trước buổi vấn đáp |
| 2026-12-09 | Claude (Opus 5.5) | Đổi fs 100 kHz → 10 kHz cho toàn repo (sinh lại dữ liệu, dò lại T0); đổi bước ước lượng f_rot sang đo khoảng cách vạch phổ (cách cũ bị aliasing ở 10 kHz); thêm ROC–AUC theo từng ngưỡng T0 vào evaluator | src/, configs/, data/, docs/, artifacts/, logs/ | Kiểm tra Nyquist bằng tính tay (Doppler lớn nhất 4.36 kHz < 5 kHz); chạy lại run_all.sh trên bản sạch (20/20 đúng, AUC = 1.000, dữ liệu sinh lại trùng từng byte); f_rot đúng 60/60 drone (train + eval, sai < 0.2 Hz); AUC đối chiếu công thức Mann–Whitney; thử lại các kiểu file hỏng (đúng mã lỗi Baseline) |
| 2026-12-18 | Claude (Opus 5.5) | Đổi bộ advanced `hard_100pts` sang 100 mẫu `.npy` + `manifest.json` (generator, đọc `.npy` trong thuật toán / evaluator / các script, thêm `--fs`); chuyển bảng có nhãn khỏi thư mục gửi đi; thêm test pytest | src/, configs/, data/advanced/, docs/, artifacts/advanced/, tests/, logs/ | 41 test pytest đạt; chạy lại run_advanced.sh (100/100 mẫu hợp lệ; T0 dò lại vẫn 410.2 Hz như bản CSV nên tập train trùng từng bit); kiểm tra thư mục eval/ không chứa nhãn; kết quả baseline 20 mẫu CSV không đổi |

## Team declaration

The team confirms that all submitted source code, data, results, and reasoning have been checked, understood, and can be explained during the presentation and individual questioning.

Team representative:  
Last updated: 2026-12-18
