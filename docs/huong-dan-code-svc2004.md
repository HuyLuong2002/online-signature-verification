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
