# online-signature-verification

Xác thực chữ ký tay trực tuyến trên SVC2004 (Task 1, Task 2): DTW, HMM, đặc trưng toàn cục và ghép điểm,
so sánh với kết quả các đội của cuộc thi SVC2004 theo đúng giao thức.
Phân công: [phan-cong-task.html](phan-cong-task.html) · Bài báo: [docs/phan-tich-bai-bao-svc2004.md](docs/phan-tich-bai-bao-svc2004.md)
· Lý thuyết: [docs/tom-tat-handbook-ch10.md](docs/tom-tat-handbook-ch10.md)

## Cấu trúc thư mục

```
online-signature-verification/
├── dataset/              Task1/, Task2/ (SVC2004), không đẩy lên git
├── src/                  module Python dùng chung
│   ├── svc_data.py       T1: đọc SVC2004
│   ├── time_functions.py T3: 14/12 hàm thời gian + bộ hàm DTW
│   ├── evaluation.py     T2: EER / DET
│   ├── svc_protocol.py   T2: giao thức SVC2004, CV theo người
│   ├── hmm_system.py     T5: HMM
│   ├── global_features.py T6: đặc trưng toàn cục + Parzen
│   ├── fusion.py         T7: chuẩn hóa và ghép điểm
│   ├── dtw_baseline.py   T4: DTW lõi
│   ├── dtw_system.py     T4: DTWVerifier (min / mean3 / team6)
│   ├── run_svc_experiments.py  T8: chạy HMM và đặc trưng toàn cục
│   ├── improved.py       bản cải tiến DTW v2, HMM v2 (dùng cho demo)
│   ├── demo_system.py    T10: enroll() / verify() thống nhất cho DTW, HMM, ghép
│   └── calibrate_demo.py T10: đưa tham số và ngưỡng từ kết quả Kaggle vào demo
├── kaggle/svc2004_kaggle.ipynb     HMM và đặc trưng toàn cục trên Kaggle
├── kaggle/svc2004_kaggle_v2.ipynb  mọi hệ thống + bản cải tiến trên Kaggle
├── svc2004_classical.ipynb  notebook chính (SVC2004)
├── models/               mô hình, không đẩy lên git
├── results/              kết quả thí nghiệm, không đẩy lên git
├── app/                  demo: server.py (API), static/index.html (canvas ký), calibration.json (tham số, ngưỡng), calibration_nen.npz (mô hình nền)
├── docs/                 ghi chú, báo cáo, slide
└── papers/               bài báo tham khảo (SVC2004, Handbook ch.10)
```

## Kết quả

EER (%) trên 40 người public của SVC2004, CV 4 fold theo người, chạy ngày 28/12/2026. Mỗi ô: skilled TB theo lượt /
skilled với một ngưỡng chung cho mọi người.

| Hệ thống | Task 1, bản cũ | Task 1, cải tiến | Task 2, bản cũ | Task 2, cải tiến |
|---|---|---|---|---|
| DTW | 10.61 / 17.30 | 8.92 / 15.90 | 7.26 / 14.45 | 6.37 / 11.65 |
| HMM | 14.28 / 26.34 | 13.49 / 18.00 | 8.96 / 18.20 | 8.87 / 13.58 |
| Ghép DTW + HMM | 11.19 / 29.85 | **8.77 / 14.87** | 7.34 / 14.22 | **5.43 / 10.62** |

Ngưỡng chung của ghép bản cũ (29.85) kém tin cậy vì mỗi fold có thang điểm riêng; nên so ghép cải tiến với DTW bản cũ.
Bản cải tiến học thêm từ chữ ký giả skilled của người train. Khoảng tin cậy, cách làm và hạn chế:
[docs/huong-dan-code-svc2004.md](docs/huong-dan-code-svc2004.md) mục 6.

## Chạy

Mọi lệnh chạy trong PowerShell, tại thư mục gốc của project.

### 1. Cài đặt

Cần **Python 3.12**: `hmmlearn` chưa có bản cài sẵn cho Python 3.14. Thư viện nằm riêng trong `.venv`, không ảnh hưởng
bản Python khác trên máy.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Các lệnh dưới gọi thẳng `.venv\Scripts\python.exe` nên không cần activate.

### 2. Chạy demo

Không cần dataset, tham số và ngưỡng đã có trong `app/`.

```powershell
.venv\Scripts\python.exe -m app.server
```

Mở http://127.0.0.1:8000, rồi:
1. Tab **Đăng ký**: nhập tên, ký 5 lần (bấm "Thêm chữ ký" sau mỗi lần), bấm "Đăng ký".
2. Tab **Xác thực**: chọn người, ký, bấm "Xác thực". Mặc định dùng phương pháp Ghép; kéo thanh ngưỡng nếu cần, "Lưu" để
   giữ ngưỡng riêng cho người đó.

Nhấn `Ctrl+C` trong terminal để dừng. Nếu cổng 8000 đang bận, thêm `--port 8001`.

Ký bằng điện thoại cùng Wi-Fi: chạy lệnh dưới rồi mở `http://<IP máy>:8000`. API không có đăng nhập, chỉ bật khi demo.

```powershell
.venv\Scripts\python.exe -m app.server --host 0.0.0.0
```

Mẫu chữ ký lưu ở `models/demo/`, không đẩy lên git. Cách hoạt động và API:
[docs/huong-dan-code-svc2004.md](docs/huong-dan-code-svc2004.md) mục 6.

### 3. Chuẩn bị dữ liệu (cho thí nghiệm và test)

Tải Task 1 và Task 2 từ [trang SVC2004](https://cse.hkust.edu.hk/svc2004/download.html), giải nén sao cho có
`dataset/Task1/Task1/U1S1.TXT` và `dataset/Task2/Task2/U1S1.TXT`.

### 4. Chạy thí nghiệm trên Kaggle (đủ mọi hệ thống và bản cải tiến)

1. Tạo file code để upload:

   ```powershell
   tar -a -c -f dataset/osv-src.zip --exclude=__pycache__ src
   ```

2. Import `kaggle/svc2004_kaggle_v2.ipynb`, Add Input hai dataset riêng tư: `svc2004` (Task1.zip, Task2.zip) và `osv-src`
   (osv-src.zip). Tùy chọn: thêm file zip kết quả lần trước để dùng lại điểm HMM và đặc trưng toàn cục cũ.
3. Accelerator để **None** (không cần GPU), bật **Internet**.
4. Chọn **Save Version → Save & Run All**. Lần chạy 28/12 mất khoảng 3,5 giờ, có dùng lại điểm cũ. Muốn chạy thử thì
   đặt `QUICK = True` ở ô cấu hình.
5. Tải file zip kết quả ở tab **Output**, giải nén vào `results/`.
6. Đưa tham số mới vào demo (khoảng 1,5 phút, tự lấy lần chạy mới nhất, không dùng lần `QUICK`), rồi chạy lại demo:

   ```powershell
   .venv\Scripts\python.exe -m src.calibrate_demo --jobs 4
   ```

### 5. Chạy thí nghiệm trên máy (chỉ HMM và đặc trưng toàn cục bản gốc)

Thử nhanh:

```powershell
.venv\Scripts\python.exe -m src.run_svc_experiments --quick
```

Chạy đủ:

```powershell
.venv\Scripts\python.exe -m src.run_svc_experiments --systems hmm global --tasks 1 2 --jobs 4
```

### 6. Kiểm tra code

Cần dataset. Thư mục `tests/` đang bị `.gitignore` bỏ qua nên không có trong bản clone từ GitHub.

```powershell
.venv\Scripts\python.exe -m pytest tests
```
