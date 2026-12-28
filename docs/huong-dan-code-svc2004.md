# Hướng dẫn code SVC2004 (phần Lương: T2, T5, T6) và chỗ nối với phần Lợi

Cập nhật 19/12/2026. Đọc kèm `docs/phan-tich-bai-bao-svc2004.md` (giao thức, bảng kết quả) và
`docs/tom-tat-handbook-ch10.md` (phương pháp).

## 1. Các file

| File | Task | Nội dung |
|---|---|---|
| `src/svc_data.py` | T1 (bản tối thiểu) | Đọc `UxSy.TXT` → `SvcSignature`; `load_svc(task)` trả về `{(user, index): SvcSignature}` |
| `src/svc_protocol.py` | T2 | Lượt thử SVC2004, chấm điểm, EER theo (người, lượt), TB / SD / Max / Min, EER ngưỡng chung, CV theo người |
| `src/hmm_system.py` | T5 | `HMMVerifier`: 14 / 12 hàm thời gian theo Handbook, HMM trái sang phải + GMM |
| `src/global_features.py` | T6 | 61 đặc trưng toàn cục từ Bảng 10.1, xếp hạng theo công thức 10.1, `GlobalParzenVerifier` |
| `src/fusion.py` | T7 | Chuẩn hóa, ghép điểm (sum / max), chọn bằng CV theo người |
| `src/run_svc_experiments.py` | T8 | Chạy CV cho HMM và đặc trưng toàn cục, ghi điểm và bảng so sánh vào `results/svc2004/` |
| `tests/test_svc_protocol.py`, `tests/test_fusion.py` | | Kiểm tra giao thức và giao diện hệ thống trên dữ liệu giả (lưu ý: `.gitignore` đang bỏ qua `/tests`) |
| `kaggle/svc2004_kaggle.ipynb` | T8 | Chạy `run_svc_experiments` trên Kaggle, vẽ đồ thị, đóng gói kết quả |

Thư viện mới: `scikit-learn`, `hmmlearn` (đã thêm vào `requirements.txt`).

## 2. Việc Lợi cần làm để nối vào

### 2.1 `src/svc_data.py` (T1)
Đây là bản tối thiểu Lương viết để chạy được phần của mình. Lợi giữ nguyên:
- class `SvcSignature` với `user`, `index`, `data` (cột theo `COLUMNS`), `genuine`, `session`,
  `has_pressure`, `channel(name)`;
- hàm `load_svc(task, root=None)` trả về dict khóa `(user, index)`.

Có thể thêm: tiền xử lý dùng chung, cache, kiểm tra dữ liệu. Hiện `hmm_system.align()` đang tự
trừ tâm và xoay. Nếu Lợi viết hàm tiền xử lý chung thì báo Lương đổi sang dùng.

Lưu ý dữ liệu: timestamp không đều (có bước âm) nên mọi module giả định 100 Hz theo chỉ số
điểm (`svc_data.FS`). Điểm nhấc bút chỉ được ghi 1 điểm cho mỗi lần nhấc (không có quỹ đạo lúc
nhấc bút), chiếm khoảng 2.5–3% số điểm.

### 2.2 Hệ thống DTW (T4) theo giao diện `Verifier`
Để chạy chung giao thức và CV, class DTW cần có:

```python
class DTWVerifier:
    needs_fit = False          # True nếu học gì đó từ người khác (ví dụ bộ phân lớp tuyến tính kiểu đội 6)
    def fit(self, sigs, users):            # sigs = load_svc(task); users = danh sách người được dùng để học
        return self
    def enroll(self, refs):                # refs: list 5 SvcSignature → "mô hình" (ví dụ list chuỗi đặc trưng)
        ...
    def score(self, model, sig) -> float:  # LỚN = giống (khoảng cách DTW thì đổi dấu)
        ...
```

Chạy một bộ tham số:

```python
from src.svc_data import load_svc
from src.svc_protocol import get_trials, run_trials, summarize, format_summary
sigs, trials = load_svc(2), get_trials()
print(format_summary(summarize(run_trials(DTWVerifier(), sigs, trials)), "DTW T2"))
```

Chọn tham số bằng CV (bắt buộc khi so với SVC2004):

```python
from src.svc_protocol import cross_validate, param_grid
res = cross_validate(DTWVerifier, param_grid(band=[None, 0.1]), sigs, trials, k=4)
print(res.summary, res.chosen)
```

Với kiểu đội 6 (bộ phân lớp tuyến tính trên vector 3 chiều), đặt `needs_fit = True` và học bộ
phân lớp trong `fit()` chỉ từ `users` được truyền vào. CV sẽ tự fit lại ở mỗi fold.

### 2.3 Ghép điểm (T7): `src/fusion.py` (đã có)
Điểm của từng hệ thống nằm ở `results/<lần chạy>/svc2004/<system>_task<t>_scores.npz`; đọc bằng
`svc_protocol.load_table()`. Khóa `(user, trial)`, giá trị `{"genuine": (10,), "skilled": (20,),
"random": (20,)}`. DTW chỉ cần lưu cùng định dạng bằng `save_table()` với tên
`dtw_task<t>_scores.npz` (dùng chung file lượt thử), rồi chạy:

```
python -m src.fusion --run-dir results/20261219_1726_svc2004/svc2004 --extra-dir <thư mục có file DTW> --systems dtw hmm --tasks 1 2
python -m src.fusion --run-dir ... --systems dtw hmm global --tasks 1 2
```

`fusion.py` chuẩn hóa điểm từng hệ thống về [0, 1] (minmax / zscore / tanh, học trên người trong tập
học của fold), ghép theo `sum` có trọng số hoặc `max`, và chọn cách ghép bằng CV theo người (cùng
fold với `svc_protocol.user_folds`). Chạy mất vài giây. Kết quả ghi vào `--run-dir`:
`fusion_<các hệ thống>_task<t>_scores.npz`, `..._cv.json`, thêm dòng vào `summary.csv` và
`comparison_fusion_....md`.

Thử trước với HMM + đặc trưng toàn cục (24/12/2026), EER %:

| | Skilled | Random |
|---|---|---|
| Task 1: HMM / toàn cục / ghép | 14.16 / 19.06 / **14.25** | 0.86 / 1.19 / **0.32** |
| Task 2: HMM / toàn cục / ghép | 9.51 / 22.11 / **9.18** | 0.67 / 2.67 / **1.16** |

Ghép với đặc trưng toàn cục gần như không giúp skilled vì hệ thống này yếu hơn HMM nhiều. Kỳ vọng
chính là ghép DTW (mạnh với skilled) với HMM (mạnh với random).

Lưu ý: cột "ngưỡng chung" của bảng ghép không có ý nghĩa nhiều, vì mỗi fold dùng tham số chuẩn hóa
riêng nên điểm giữa các fold không cùng thang.

## 3. File lượt thử

`results/svc2004_trials.json` được tạo tự động lần đầu (seed 2004), hoặc tạo lại bằng
`python -m src.svc_protocol --make-trials`. Cùng seed thì hai máy sinh ra file giống hệt nhau,
nên dù `results/` không được đẩy lên git, hai người vẫn dùng chung một bộ lượt thử.

## 4. Chạy

**Trên Kaggle (khuyên dùng):** notebook `kaggle/svc2004_kaggle.ipynb`. Add Input hai dataset
`svc2004` (Task1.zip, Task2.zip) và `osv-src` (file `osv-src.zip` = thư mục `src/` mới), để
Accelerator là None (HMM chạy CPU), bật Internet để cài `hmmlearn`. Notebook chấm song song lưới
HMM trên 4 nhân, vẽ đồ thị so sánh với SVC2004 và đóng gói kết quả kèm link tải.

**Trên máy:**

```
pip install -r requirements.txt
python -m src.run_svc_experiments --quick                       # thử nhanh, vài phút
python -m src.run_svc_experiments --systems hmm global --tasks 1 2 --jobs 4
python -m pytest tests/test_svc_protocol.py
```

Trên Windows, nếu chạy chậm bất thường thì đặt `set OMP_NUM_THREADS=1` trước khi chạy (k-means
của scikit-learn có thể dùng quá nhiều luồng).

## 5. Ghi chú về cách làm

- **EER theo (người, lượt):** mỗi lượt có 10 điểm thật và 20 điểm giả, ngưỡng riêng cho từng lượt
  (a posteriori), đúng cách đọc bảng SVC2004. Cột `*_global` là EER với một ngưỡng chung cho mọi
  người: khó hơn nhiều, dùng để thảo luận tính thực tế.
- **HMM:** chuẩn hóa z riêng từng chữ ký cho kết quả tốt hơn chuẩn hóa theo tập đăng ký của người
  đó (thử trên 3 lượt đầu Task 2: 10.1% so với 17.2% EER skilled). Nhiều Gauss (M = 16–64) tốt
  hơn hẳn ít Gauss (M = 2, khoảng 27%).
- **Đặc trưng toàn cục:** chuẩn hóa và xếp hạng chỉ dùng chữ ký thật của người trong tập học của
  fold. 61 đặc trưng tính được trên SVC2004 (bỏ đặc trưng cần phạm vi thu nhận của thiết bị hoặc
  ngưỡng độ cong không nêu trong sách).

## 6. Bản cải tiến (v2) và demo (T10)

### 6.1 Kết quả bản cải tiến

Nguồn: `kaggle/svc2004_kaggle_v2.ipynb` mục 7, chạy đủ trên Kaggle ngày 28/12/2026
(`results/svc2004_20261228_1250_svc2004/`, 40 người × 10 lượt, `QUICK = False`). EER (%), CV 4 fold theo người:

| Task | Hệ thống | Skilled TB, cũ → mới | Thay đổi [KTC 95%] | Skilled ngưỡng chung | Random TB | Random ngưỡng chung |
|---|---|---|---|---|---|---|
| 1 | DTW | 10.61 → 8.92 | −1.69 [−3.71, +0.11] | 17.30 → 15.90 | 0.02 → 0.18 | 2.62 → 0.98 |
| 1 | HMM | 14.28 → 13.49 | −0.78 [−3.06, +1.58] | 26.34 → 18.00 | 0.86 → 0.22 | 10.95 → 1.25 |
| 1 | **Ghép DTW + HMM** | 11.19 → **8.77** | −2.42 [−4.41, −0.71] | 29.85 → **14.87** | 0.02 → 0.06 | 2.66 → 0.45 |
| 2 | DTW | 7.26 → 6.37 | −0.89 [−1.83, −0.04] | 14.45 → 11.65 | 0.22 → 0.19 | 1.55 → 0.65 |
| 2 | HMM | 8.96 → 8.87 | −0.09 [−2.44, +2.16] | 18.20 → 13.58 | 0.56 → 0.14 | 4.90 → 0.48 |
| 2 | **Ghép DTW + HMM** | 7.34 → **5.43** | −1.91 [−3.41, −0.59] | 14.22 → **10.62** | 0.24 → 0.07 | 3.10 → 0.25 |

"TB" là EER trung bình theo (người, lượt), ngưỡng riêng từng lượt như SVC2004. "Ngưỡng chung" là một ngưỡng
cho mọi người, đúng cách demo chấm. Khoảng tin cậy (KTC) tính bằng bootstrap theo người cho cột skilled TB.

**Đọc kết quả:**
- Ghép v2 tốt nhất ở cả hai task và giảm rõ (KTC không chứa 0). Khác bản cũ, ghép v2 có EER skilled thấp hơn DTW đơn.
- Cột ngưỡng chung của **ghép bản cũ** (nhất là 29.85) kém tin cậy vì mỗi fold chuẩn hóa điểm theo thang riêng. Mốc
  so công bằng hơn cho ghép v2 Task 1 là DTW đơn bản cũ: 17.30 → 14.87.
- DTW v2: Task 2 giảm nhẹ; Task 1 chưa kết luận được vì KTC còn chứa 0.
- HMM v2 không giảm rõ EER theo lượt. Cái lợi nằm ở ngưỡng chung: 26.34 → 18.00 và 18.20 → 13.58.
- DTW Task 1 có random TB tăng nhẹ, 0.02 → 0.18.
- So với đội tốt nhất trên cùng 40 người (skilled TB): Task 1 8.77 so với 5.50 (đội 6), vẫn kém; Task 2 5.43 so với
  6.90 (đội 19).

**Cách làm:**
- **DTW v2:** gộp khoảng cách tới mẫu gần nhất của 5 bộ hàm (Task 1: `hb12`, `dxdy`, `xy`, và `hb12`, `dxdy` đã lọc
  nhiễu Gauss, ký hiệu `~1.5`), thêm độ ổn định của 5 mẫu đăng ký (`norm`) và chênh lệch số điểm, số nét (`len`).
  Hồi quy logistic học trọng số. CV chọn cấu hình gộp ở 3/4 fold Task 1 và 2/4 fold Task 2, các fold còn lại chọn một bộ hàm.
- **HMM v2:** mô hình nền 8 trạng thái × 32 Gauss học từ người train, điều chỉnh MAP (hệ số 4) theo 5 mẫu đăng ký.
  Điểm là tỉ số log-likelihood, chuẩn hóa theo người bằng cách bỏ lần lượt từng mẫu đăng ký ra.
- **Ghép v2:** tổng có trọng số của hai logit; trọng số DTW trung bình 0.55 (Task 1), 0.60 (Task 2).

**Cần nêu trong báo cáo:**
- Bản v2 học cả từ chữ ký giả skilled của người train. Hệ thống cũ chỉ dùng chúng để chọn tham số.
- Các cấu hình ứng viên được nghĩ ra sau khi đã xem kết quả trên chính 40 người này, nên số v2 có thể hơi lạc quan.
- Lần chạy này rút lưới HMM v2 còn `(8, 32)` để kịp thời gian (dòng `V2_HMM` trong ô 7.2); chưa chạy đủ trên Kaggle
  với `(8, 64)` và `(16, 32)`.

### 6.2 Demo

| File | Nội dung |
|---|---|
| `src/improved.py` | Đặc trưng DTW v2, HMM v2 cho một chữ ký (cùng công thức với notebook) |
| `src/demo_system.py` | `from_strokes()`, `enroll()`, `verify()` chung cho `dtw`, `hmm`, `fusion` |
| `src/calibrate_demo.py` | Lấy tham số và điểm CV từ kết quả Kaggle, ghi `app/calibration.json`, `app/calibration_nen.npz` |
| `app/server.py` | API FastAPI, lưu mỗi người một file JSON trong `models/demo/` (không lên git) |
| `app/static/index.html` | Canvas ghi nét bằng Pointer Events, thanh ngưỡng, bảng điểm ba phương pháp |

**Chạy:** `python -m app.server`, mở http://127.0.0.1:8000. Ký bằng điện thoại cùng Wi-Fi thì thêm
`--host 0.0.0.0` rồi mở `http://<IP máy>:8000`; API không có đăng nhập nên chỉ bật khi demo.

**Đầu vào.** Demo dùng chuột / cảm ứng nên không có áp lực đáng tin: dùng cấu hình Task 1. Canvas gửi
`[x, y, t, pressure]` (pressure được lưu nhưng không dùng). Server nội suy mỗi nét về 100 Hz, đặt
`button = 0` ở điểm đầu nét và bỏ thời gian nhấc bút, giống file SVC2004.

**Tham số** lấy từ `demo_v2_task1.json`: cấu hình được CV chọn nhiều nhất, học lại trên đủ 40 người. Điểm hiển thị
là sigmoid của logit, trong [0, 1]. Trọng số ghép DTW / HMM: 0.55 / 0.45. Phương pháp mặc định là **ghép**.

**Ngưỡng mặc định** là ngưỡng chung tại EER skilled, tính trên điểm CV Task 1 (%):

| Phương pháp | Ngưỡng cũ → mới | EER skilled cũ → mới | FAR random | FRR |
|---|---|---|---|---|
| DTW | 0.697 → 0.520 | 17.30 → 15.90 | 0.00 | 15.90 |
| HMM | 0.661 → 0.748 | 22.07 → 18.00 | 0.00 | 18.00 |
| Ghép DTW + HMM | 0.685 → 0.603 | 16.62 → 14.87 | 0.00 | 14.88 |

Không so ngưỡng cũ với ngưỡng mới: thang điểm đã đổi, ngưỡng thấp hơn không có nghĩa là dễ dãi hơn. Cần so EER.
EER cũ ở bảng này là của demo cũ (tham số cố định, chọn trên chính 40 người) nên khác cột ngưỡng chung ở mục 6.1.
Chuột / cảm ứng khác bảng Wacom của SVC2004, nên các tỉ lệ trên chưa chắc đúng với chữ ký ký trên demo. Có thể
kéo thanh ngưỡng rồi bấm "Lưu" cho từng người.

**Mẫu đăng ký quá giống nhau.** Khi 5 mẫu gần như trùng nhau, mẫu số chuẩn hóa DTW rất nhỏ và chữ ký thật bị từ
chối nhầm. Demo chặn độ ổn định của mẫu đăng ký trong khoảng gặp ở 400 lượt Task 1 (`norm_range`, `loo_range`
trong `app/calibration.json`), nên điểm của SVC2004 không đổi.

**Mẫu đăng ký từ bản cũ** được tự tính lại từ nét ký đã lưu, không cần ký lại. Ngưỡng riêng đã lưu bị bỏ vì thang
điểm đã đổi.

**API** (JSON; lỗi trả `{"detail": "..."}`):

| Lệnh | Thân yêu cầu | Trả về |
|---|---|---|
| `POST /enroll` | `user`, `signatures` (5 chữ ký), `overwrite` | người vừa tạo; 409 nếu đã có |
| `POST /verify` | `user`, `signature`, `method` (mặc định `fusion`), `threshold` (tùy chọn) | `accepted`, `score`, `threshold`, `scores` |
| `POST /threshold` | `user`, `method`, `threshold` (`null` = mặc định) | người vừa sửa |
| `POST /samples`, `POST /delete` | `user` | nét của 5 mẫu / tên đã xóa |
| `GET /users`, `GET /config` | | danh sách người / ngưỡng và FAR, FRR theo ngưỡng |

Một chữ ký là danh sách nét, một nét là danh sách điểm `[x, y, t_ms, pressure]`.

**Kiểm tra:** `python -m pytest tests/test_demo.py`.

**Cập nhật tham số** sau khi chạy lại notebook: giải nén kết quả vào `results/` rồi chạy
`python -m src.calibrate_demo --jobs 4` (tự lấy lần chạy mới nhất).
