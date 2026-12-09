# Phân tích 2 bài báo: Xác thực chữ ký online

> Phân tích theo workflow `/research:compare` trong `skills/skill.md`.

**Kết luận nhanh:**
- Nếu mục tiêu là chống giả mạo có chủ đích (skilled forgery), phương pháp mạng Siamese hồi quy hai chiều (BLSTM) của Tolosana và cộng sự tốt hơn rõ.
- Với giả mạo ngẫu nhiên (random forgery), DTW vẫn tốt hơn.
- Đề xuất: kết hợp DTW với Siamese BLSTM, pretrain trên DeepSignDB rồi đánh giá trên MOBISIG.
- MOBISIG và SVC2004 tải miễn phí được ngay.

**Lưu ý:** Hai bài chạy trên dataset khác nhau, giao thức khác nhau và cách tính EER khác nhau, nên không so trực tiếp các con số được. Kết luận trên dựa vào so sánh nội bộ trong từng bài.

---

## 1. Tóm tắt từng bài (`/research:summarize`)

### Bài A — MOBISIG

- **Tiêu đề:** Online Signature Verification on MOBISIG Finger-Drawn Signature Corpus
- **Tác giả:** Margit Antal, László Zsolt Szabó, Tünde Tordai
- **Năm:** 2018
- **Nơi đăng:** *Mobile Information Systems*
- **Loại nguồn:** Bài báo khoa học (paper)

#### Luận điểm chính
Giới thiệu MOBISIG, dataset chữ ký vẽ bằng ngón tay trên màn hình cảm ứng điện dung. Bài cho thấy chữ ký vẽ tay có thể dùng làm sinh trắc học với độ chính xác chấp nhận được.

#### Kết quả chính (15 mẫu đăng ký)
1. DTW với đặc trưng cục bộ (local features) đạt aEER 5.81% với skilled forgery và 0.01% với random forgery. aEER là EER tính theo ngưỡng riêng từng người dùng, chọn sau khi đã biết kết quả (a posteriori).
2. Khi dùng ngưỡng chung, EER của DTW với skilled forgery lên tới 20.82%.
3. Bộ dò bất thường Manhattan trên 62 đặc trưng toàn cục (global features) đạt EER ngưỡng chung tốt nhất với skilled forgery là 14.31%, aEER 9.35%.
4. Thêm áp lực (pressure) chỉ cải thiện aEER. Bài không dùng dữ liệu gia tốc kế và con quay hồi chuyển.
5. Trên cùng phương pháp, MOBISIG cho kết quả tốt hơn DooDB.

#### Phương pháp
- **DTW:** chuỗi tọa độ x, y, sai phân bậc 1 và bậc 2, cùng áp lực.
- **Bốn bộ dò bất thường trên đặc trưng toàn cục:** Euclidean, Manhattan, kNN, one-class SVM.
- Hệ thống phụ thuộc người viết (writer-dependent).

#### Hạn chế
- Chỉ có 83 người, 77% dưới 25 tuổi.
- Chữ ký là "giả chữ ký" (pseudo-signature) theo họ được giao, không phải chữ ký thật.
- Người làm giả không phải chuyên gia.
- Con số đẹp nhất là aEER a posteriori, thiếu thực tế.

#### Áp dụng được
- Dataset tải tự do.
- DTW là baseline đơn giản, rất mạnh với random forgery.

---

### Bài B — Recurrent Siamese Networks

- **Tiêu đề:** Exploring Recurrent Neural Networks for On-Line Handwritten Signature Biometrics
- **Tác giả:** Ruben Tolosana, Ruben Vera-Rodriguez, Julian Fierrez, Javier Ortega-Garcia
- **Năm:** 2018
- **Nơi đăng:** *IEEE Access*
- **Loại nguồn:** Bài báo khoa học (paper)

#### Luận điểm chính
Mạng hồi quy LSTM/GRU dạng Siamese học thước đo khác biệt giữa hai chữ ký. Cách này chạy tốt cho xác thực chữ ký online dù dữ liệu ít, trong bối cảnh độc lập người viết (writer-independent).

#### Kết quả chính
Tập đánh giá gồm 100 người chưa thấy khi huấn luyện; chữ ký đăng ký lấy từ phiên 1.

1. Huấn luyện chỉ với cặp chính chủ / skilled forgery, BLSTM đạt EER 4.75% với 4 mẫu đăng ký (4vs1) và 5.60% với 1 mẫu (1vs1). Baseline DTW đạt 7.75% và 10.17%.
2. Huấn luyện với cả hai loại giả mạo, BLSTM đạt 5.50% với skilled và 3.00% với random.
3. DTW vẫn thắng với random forgery: 0.50%.
4. Kiến trúc hai chiều hội tụ nhanh hơn, khoảng 50 vòng lặp so với 140 của LSTM thường.

#### Phương pháp
- **Dataset:** BiosecurID: 400 người, 4 phiên cách nhau 2 tháng, bút trên bảng Wacom.
- **Chia dữ liệu:** 300 người dùng để phát triển, 100 người để đánh giá.
- **Đầu vào:** 23 hàm thời gian.
- **Mạng:** 2 lớp RNN và một lớp sigmoid.

#### Hạn chế
- Chỉ thử trên bút, chưa thử ngón tay.
- Mô hình phức tạp hơn thì overfit.
- Random forgery kém DTW.
- Baseline DTW là hệ thống của chính nhóm tác giả.

#### Áp dụng được
- Không phải huấn luyện lại khi có người dùng mới.
- Chỉ cần 1–4 chữ ký đăng ký.

---

## 2. Đánh giá chất lượng nguồn

| Tiêu chí | Bài A (MOBISIG) | Bài B (RNN Siamese) |
|---|---|---|
| Độ tin cậy | Trung bình: tạp chí có phản biện, nhóm nhỏ | Cao: IEEE Access, BiDA Lab là nhóm đầu ngành |
| Bằng chứng | Trung bình: 83 người, có so với DooDB | Cao: 400 người, tách người phát triển và người đánh giá |
| Độ mới | Thấp: 2018 | Thấp: 2018 |
| Khách quan | Trung bình: tác giả đánh giá dataset của chính mình | Trung bình: dataset và baseline đều của nhóm |

**Cảnh báo về độ mới:** Cả hai bài đều đã hơn 8 năm tuổi, trong khi deep learning thay đổi rất nhanh. Chính nhóm của bài B sau đó đã ra DeepSignDB và DeepSign (2021), đó mới là state-of-the-art gần đây hơn.

---

## 3. So sánh (`/research:compare`)

| Khía cạnh | Bài A | Bài B |
|---|---|---|
| Phương pháp | DTW + bộ dò bất thường | Siamese LSTM/GRU, hai chiều |
| Loại hệ thống | Phụ thuộc người viết | Độc lập người viết |
| Thiết bị nhập | Ngón tay, màn hình điện dung, khoảng 60 Hz | Bút, Wacom, 100 Hz |
| Dataset | MOBISIG (83 người), DooDB (100 người) | BiosecurID (400 người) |
| Skilled, ngưỡng chung | 14.31% (Manhattan), 20.82% (DTW) | 4.75–5.50% |
| Random forgery | 1.68% EER, 0.01% aEER (DTW) | 3.00% (RNN), 0.50% (DTW) |
| Số mẫu đăng ký | 15 | 1–4 |
| Cần dữ liệu huấn luyện lớn | Không | Có (300 người) |

### Hai bài đồng thuận ở
- DTW rất mạnh với random forgery: khoảng 0.5–1.7% EER ở cả hai bài.
- Ngưỡng chung làm EER tăng mạnh so với ngưỡng riêng từng người. Vì vậy chuẩn hóa điểm (score normalization) là cần thiết.
- Có giám sát và nhiều phiên thu thập thì đánh giá mới có ý nghĩa.

### Điểm tranh cãi
Bài A cho rằng DTW tốt nhất với skilled forgery, nhưng đó là theo aEER (5.81%), vốn dùng ngưỡng chọn sau khi đã biết kết quả. Bài B cho thấy DTW thua BLSTM khi dùng EER thông thường. Bài B không nói gì về việc dùng ngưỡng riêng từng người. Số của bài B đáng tin hơn cho triển khai thật.

### Khoảng trống (hướng nghiên cứu cho đề tài)
- Chưa ai thử RNN Siamese trên chữ ký vẽ bằng ngón tay.
- Chưa ai thử dữ liệu cảm biến IMU của MOBISIG.
- Chưa có so sánh trên cùng một dataset.

---

## 4. Đề xuất phương pháp

Hệ thống hai tầng theo đúng hướng bài B gợi ý ở cuối bài:

1. **Tầng 1 — DTW:** dùng đặc trưng sai phân bậc 1 (x1, y1), loại nhanh các random forgery.
2. **Tầng 2 — Siamese BLSTM:** dùng 23 hàm thời gian như bài B, cộng thêm áp lực và diện tích ngón tay có trong MOBISIG. Tầng này chặn skilled forgery.
3. **Huấn luyện:** pretrain trên DeepSignDB vì có phần dữ liệu vẽ bằng ngón tay. Sau đó đánh giá hoặc fine-tune trên MOBISIG, tách người dùng như bài B. 83 người là quá ít để huấn luyện từ đầu.
4. **Báo cáo:**
   - Công bố cả EER ngưỡng chung lẫn aEER để so được với bài A.
   - Dùng giao thức 1vs1 và 4vs1 để so được với bài B.

---

## 5. Dataset

| Dataset | Quy mô | Thiết bị nhập | Cách lấy |
|---|---|---|---|
| **MOBISIG** | 83 người, 45 chữ ký thật + 20 giả mạo mỗi người, 3 phiên | Ngón tay (Nexus 9), có áp lực, diện tích ngón, IMU | Tải trực tiếp: [MOBISIG.ZIP](http://www.ms.sapientia.ro/~manyi/mobisig/MOBISIG.ZIP) ([trang mô tả](https://www.ms.sapientia.ro/~manyi/mobisig.html)) |
| **SVC2004** Task 1/2 | 40 người được công bố, 20 thật + 20 giả mỗi người | Bút; Task 2 có áp lực và góc bút | Tải tự do cho nghiên cứu: [trang download](https://cse.hkust.edu.hk/svc2004/download.html) |
| **DeepSignDB** | 1526 người, 8 thiết bị, gồm cả BiosecurID | Bút và ngón tay | Có người hướng dẫn ký license rồi email `atvs@uam.es`: [GitHub](https://github.com/BiDAlab/DeepSignDB) |
| **BiosecurID, DooDB, MCYT** | Lần lượt 400, 100 (ngón tay), 330 người | Bút / ngón tay | Qua [BiDA Lab](https://bidalab.eps.uam.es/listdatabases), cũng cần license |

### Kế hoạch lấy dữ liệu
1. Bắt đầu ngay với **MOBISIG** và **SVC2004** vì không cần thủ tục.
2. Song song, nhờ giảng viên hướng dẫn ký license **DeepSignDB**: điều kiện ghi rõ người ký phải là giảng viên hoặc nghiên cứu viên biên chế. Đó là dataset quan trọng nhất nếu chọn hướng deep learning.
3. DeepSignDB còn dùng cho benchmark [SVC-onGoing](https://sites.google.com/view/SVC2021), nên có thể so kết quả với các nhóm khác.

---

## 6. Trích dẫn (APA 7)

- Antal, M., Szabó, L. Z., & Tordai, T. (2018). Online signature verification on MOBISIG finger-drawn signature corpus. *Mobile Information Systems, 2018*, Article 3127042. https://doi.org/10.1155/2018/3127042 `[Primary]`
- Tolosana, R., Vera-Rodriguez, R., Fierrez, J., & Ortega-Garcia, J. (2018). Exploring recurrent neural networks for on-line handwritten signature biometrics. *IEEE Access, 6*, 5128–5138. https://doi.org/10.1109/ACCESS.2018.2793966 `[Primary]`

> File PDF đang có là bản "accepted, chưa biên tập hoàn chỉnh", nên trang 5128–5138 lấy theo bản chính thức. Nên kiểm lại trên IEEE Xplore trước khi nộp.
