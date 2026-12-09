# Phần việc của Lợi: T1, T3, T6 (và chuẩn bị cho T7, T8)

## Các file

| File | Task | Nội dung |
|---|---|---|
| `src/data.py` | T1 | Đọc CSV MOBISIG, `Signature`, tiền xử lý, xử lý độ dài chuỗi |
| `src/time_functions.py` | T3 | 23 hàm thời gian theo Bảng I của [1], kênh MOBISIG, các bộ đặc trưng, chuẩn hóa |
| `src/dtw_baseline.py` | T6, T7, T8 | DTW vectorize, giao thức, EER/aEER, ghép điểm DTW + RNN, `align_pair` cho TA-RNN |
| `tests/test_loi_pipeline.py` | | 7 test (`python -m pytest tests -q`) |
| `results/dtw_*/dtw_baseline.csv` | T6, T7 | Kết quả DTW (file điểm `.npz` không đẩy lên git) |

## Dùng từ phía mô hình (cho Lương)

```python
from src.data import load_mobisig, group_by_owner, pad_sequences
from src.time_functions import extract, FEATURE_SETS, ChannelNormalizer

sigs = load_mobisig()                     # 5395 chữ ký; lần đầu ~9 s, sau đó đọc cache ~0.2 s
groups = group_by_owner(sigs)             # {owner: {"genuine": [45], "skilled": [20]}}
f = extract(sigs[0], "tf23")              # (N, 23) float32, z-score từng kênh trong chữ ký
X, lengths = pad_sequences([f, ...])      # (B, L, D) + độ dài thật, dùng cho pack_padded_sequence
```

- `Signature` có các trường `owner`, `writer`, `genuine`, `index`, `session`, `data` (N × 13 cột theo `COLUMNS`) và `key` (duy nhất, dùng làm khóa cache đặc trưng).
- Phiên: chữ ký thật 1–15 thuộc phiên 1, 16–30 phiên 2, 31–45 phiên 3; chữ ký giả 1–10 thuộc phiên 2, 11–20 phiên 3 (theo [2]).
- Bộ đặc trưng: `tf11`, `tf23`, `tf23+fa`, `tf23+fa+acc`, `tf23+fa+imu`, và các bộ của [2] (`xy`, `x1y1`, `x2y2`, `xyx1y1x2y2`, `xyx1y1x2y2pp1`).
- Nếu muốn chuẩn hóa toàn cục thay cho z-score từng chữ ký: `extract(..., normalize="none")` rồi `ChannelNormalizer().fit(feats_dev)`, sau đó `.save()` ra JSON để xuất cùng mô hình (T9).
- Ghép điểm DTW + RNN: `dtw_baseline.fuse(dtw_dist, rnn_score, w, dtw_stats, rnn_stats)`. DTW trả về **khoảng cách** (nhỏ là giống), còn `eer(..., higher_is_genuine=True)` dùng cho điểm sigmoid.

## Đặc điểm dữ liệu cần biết

- Độ dài chữ ký: min 46, trung vị 187, p95 443, max 1518 điểm. Lấy mẫu theo sự kiện, khoảng 17 ms/điểm (~60 Hz).
- Không có cột nhấc tay (pen-up). Chỗ nhấc ngón chỉ thể hiện qua khoảng trống timestamp (p99 ≈ 171 ms).
- 652 file có timestamp trùng nhau: `clean()` giữ điểm cuối của mỗi timestamp.
- **Con quay toàn 0 ở 1820/5395 file (34%)**, rải ở 67 người, không theo người cụ thể, nên mặc định không dùng gyro. Gia tốc kế có ở mọi file.

## Kết quả DTW (83 người, EER % với ngưỡng chung / aEER % với ngưỡng riêng từng người)

**Kiểm chứng cài đặt:** tái lập giao thức của [2] (15 chữ ký đăng ký ở phiên 1, kiểm tra phiên 2, điểm trung bình):

| Đặc trưng | Skilled EER | Random EER | Random aEER | Số công bố trong [2] |
|---|---|---|---|---|
| xy | 21.13 | 1.69 | 0.31 | Skilled EER 20.82 |
| x1y1 | 27.06 | 1.53 | 0.01 | Random EER 1.41, aEER 0.01 |

**Giao thức của đồ án** (đăng ký bằng N chữ ký đầu của phiên 1, kiểm tra phiên 2 và 3; 4vs1 = trung bình 4 điểm như [1]):

| Đặc trưng | Đăng ký | Skilled EER | Random EER | Skilled aEER |
|---|---|---|---|---|
| x1y1 | 1vs1 | 35.37 | 3.21 | 25.14 |
| x1y1 | 4vs1 | 33.42 | 2.13 | 15.70 |
| tf23 | 1vs1 | 24.58 | 3.41 | 17.53 |
| tf23 | 4vs1 | 22.48 | 1.41 | 11.07 |
| tf23 | 10vs1 | 19.95 | 1.13 | 8.64 |

**Ablation đầu vào** (4vs1, điểm trung bình): `xy` 29.09 · `xyx1y1x2y2pp1` 33.61 · `tf11` 23.42 · `tf23` 22.48 · `tf23+fa` 22.34 · `tf23+fa+acc` 21.20 (skilled EER). Lấy **min** thay vì trung bình 4 điểm giảm thêm khoảng 2–2.5 điểm EER (tf23: 19.95).

Nhận xét:
- 23 hàm thời gian tốt hơn hẳn các đặc trưng đơn giản của [2] với skilled forgery (22.5% so với 29–34%).
- Diện tích ngón tay gần như không giúp. Gia tốc kế giảm nhẹ skilled EER nhưng làm random EER kém đi.
- Khoảng cách phiên lớn: kiểm tra cả phiên 3 làm EER cao hơn so với chỉ kiểm tra phiên 2 như [2].
- So với [1] (bút trên Wacom, DTW 7.75% EER 4vs1), ngón tay khó hơn nhiều. Đây là điểm để thảo luận trong mục 5.3 của báo cáo.

Chạy lại: `python -m src.dtw_baseline --features x1y1 tf23 --enroll 1 4 10 --users 63-83 --out results/dtw_eval` (thay `--users` bằng tập eval chính thức sau khi chốt T2).
