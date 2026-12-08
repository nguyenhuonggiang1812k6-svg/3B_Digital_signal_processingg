# AI usage declaration

Teams may use AI during development, but they must verify the results and take responsibility for the submitted work.

| Date | Tool/model | Purpose | Affected part | How the team verified it |
|---|---|---|---|---|
| 2026-12-08 | Claude (Opus 5.5) | Viết code generator, thuật toán STFT/bandwidth/T0, evaluator, tài liệu theo Baseline v1.0; đổi đầu vào sang CSV; sinh bộ 20 mẫu; rà soát repo | src/, configs/, data/, docs/, artifacts/, logs/ | Đã chạy lại run_all.sh từ đầu trên bản sạch (20/20 đúng, dữ liệu sinh lại trùng từng byte) và thử 14 kiểu file hỏng (đúng mã lỗi Baseline). Nhóm vẫn cần tự đọc hiểu code và đối chiếu lý thuyết trước buổi vấn đáp |

## Team declaration

The team confirms that all submitted source code, data, results, and reasoning have been checked, understood, and can be explained during the presentation and individual questioning.

Team representative:  
Last updated: 2026-12-08
