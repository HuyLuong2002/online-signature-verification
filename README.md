# online-signature-verification

Xác thực chữ ký tay trực tuyến trên SVC2004 (Task 1, Task 2): DTW, HMM, đặc trưng toàn cục và ghép điểm,
so sánh với kết quả các đội của cuộc thi SVC2004 theo đúng giao thức.
Phân công: [phan-cong-task.html](phan-cong-task.html) · Bài báo: [docs/phan-tich-bai-bao-svc2004.md](docs/phan-tich-bai-bao-svc2004.md)
· Lý thuyết: [docs/tom-tat-handbook-ch10.md](docs/tom-tat-handbook-ch10.md)

## Cấu trúc thư mục

```
online-signature-verification/
├── dataset/              Task1/, Task2/ (SVC2004); MOBISIG/ (hướng cũ), không đẩy lên git
├── src/                  module Python dùng chung
│   ├── data.py           T1: đọc và tiền xử lý
│   ├── time_functions.py T3: hàm thời gian
│   ├── evaluation.py     T2: chia người, giao thức, EER / aEER / DET
│   ├── pairs.py          T4: tạo cặp chữ ký, đặc trưng độ dài cố định, DataLoader
│   ├── model.py          T5: Siamese RNN (lstm, gru, blstm, bgru), đo tốc độ
│   ├── train.py          T5: huấn luyện, early stopping theo EER validation
│   └── dtw_baseline.py   T6: baseline DTW
├── kaggle/train_kaggle.ipynb  Siamese RNN trên GPU Kaggle (hướng cũ)
├── svc2004_classical.ipynb  notebook chính (SVC2004)
├── mobisig_deep.ipynb    Siamese RNN trên MOBISIG (hướng cũ)
├── models/               mô hình tải về từ Kaggle, không đẩy lên git
├── results/              kết quả thí nghiệm, không đẩy lên git
├── app/                  UI + API (T10)
├── docs/                 ghi chú, báo cáo, slide
└── papers/               bài báo tham khảo (SVC2004, Handbook ch.10)
```

## Chạy

1. Tải dữ liệu Task 1 và Task 2 từ [trang SVC2004](https://cse.hkust.edu.hk/svc2004/download.html),
   giải nén sao cho có `dataset/Task1/Task1/U1S1.TXT` và `dataset/Task2/Task2/U1S1.TXT`.
2. Cài thư viện:

```
pip install -r requirements.txt
```

3. Mở `svc2004_classical.ipynb` và chạy từ trên xuống.
