# online-signature-verification

Xác thực chữ ký tay trực tuyến: Siamese RNN trên MOBISIG, so sánh với baseline DTW.
Phân công: [phan-cong-task.html](phan-cong-task.html) · Phân tích bài báo: [phan-tich-bai-bao.md](phan-tich-bai-bao.md)

## Cấu trúc thư mục

```
online-signature-verification/
├── dataset/              MOBISIG/ (USER1 … USER83), không đẩy lên git
├── src/                  module Python dùng chung
│   ├── data.py           T1: đọc và tiền xử lý
│   ├── time_functions.py T3: hàm thời gian
│   └── dtw_baseline.py   T6: baseline DTW
├── mobisig_deep.ipynb    notebook chính (máy cá nhân hoặc Kaggle)
├── svc2004_classical.ipynb
├── models/               mô hình tải về từ Kaggle, không đẩy lên git
├── results/              kết quả thí nghiệm, không đẩy lên git
├── app/                  UI + API (T10)
├── docs/                 ghi chú, báo cáo, slide
└── paper/                bài báo tham khảo
```

## Chạy

1. Tải [MOBISIG.ZIP](https://www.ms.sapientia.ro/~manyi/mobisig.html) và giải nén sao cho có `dataset/MOBISIG/USER1/`.
2. Cài thư viện:

```
pip install -r requirements.txt
```

3. Mở `mobisig_deep.ipynb` và chạy từ trên xuống.
