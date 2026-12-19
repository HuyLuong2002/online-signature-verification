# Phân tích bài báo nền tảng: SVC2004

> D.-Y. Yeung, H. Chang, Y. Xiong, S. George, R. Kashi, T. Matsumoto, G. Rigoll,
> "SVC2004: First International Signature Verification Competition",
> *Proc. ICBA 2004*, LNCS 3072, pp. 16–22, Springer, 2004. doi:10.1007/978-3-540-25948-0_3
>
> File: `papers/Yeung2004_SVC2004_First_International_Signature_Verification_Competition.pdf`
> (bản của tác giả, tải từ trang HKUST). Bảng kết quả trên 40 người public lấy ở trang kết quả
> của cuộc thi (bản lưu: `papers/SVC2004_results-EER1.html`, `-EER2.html`), xem mục 5.

Tài liệu đi kèm: `docs/tom-tat-handbook-ch10.md` (chương 10 *Handbook of Biometrics*, Fierrez &
Ortega-Garcia). Chương này dùng SVC2004 làm benchmark và mô tả hệ thống HMM mà chính hai tác
giả đã nộp vào cuộc thi.

---

## 1. Vì sao chọn SVC2004

| Tiêu chí | SVC2004 | MOBISIG + Tolosana 2018 (hướng cũ) |
|---|---|---|
| Tải dữ liệu | Có sẵn công khai cho nghiên cứu, đã có trong `dataset/Task1`, `dataset/Task2` | Có sẵn |
| Giao thức đánh giá | Cố định, do ban tổ chức đặt ra, mọi đội dùng chung | Phải tự chế lại cho MOBISIG |
| Số liệu để so | **Có bảng EER của từng đội trên đúng 40 người public** | Bài gốc chạy trên BiosecurID (không public), không có số trên MOBISIG |
| Phương pháp tham chiếu | DTW (đội thắng), HMM (Fierrez, mô tả trong Handbook ch.10) | Siamese RNN cần nhiều người để học |

Kết quả Siamese RNN trên MOBISIG (19/12/2026, dropout 0.2) cho thấy vấn đề: EER skilled trên
tập eval khoảng 25–38%, epoch tốt nhất thường là 2–10, train loss gần 0. Mô hình học thuộc
50 người train. Với SVC2004 chỉ có 40 người, các phương pháp cổ điển (DTW, HMM, đặc trưng toàn
cục) là hướng chính. Đây cũng là những phương pháp mà các đội SVC2004 dùng, nên so sánh được
trực tiếp.

## 2. Bộ dữ liệu

**Hai task, hai cơ sở dữ liệu riêng:**

| | Task 1 | Task 2 |
|---|---|---|
| Mục tiêu | Thiết bị nhỏ dùng bút (PDA) | Bảng số hóa (digitizing tablet) |
| Cột trong file | x, y, timestamp, button status | x, y, timestamp, button status, azimuth, altitude, pressure |
| 40 người đầu (public) | Khác với Task 2 | Khác với Task 1 |
| 60 người sau (ẩn) | Giống Task 2 nhưng bỏ 3 cột cuối | |

- Mỗi người: **20 chữ ký thật** (S1–S20) và **20 chữ ký giả skilled** (S21–S40).
- File `UxSy.TXT`: dòng đầu là số điểm, mỗi dòng sau là một điểm. `x` = mã người, `y` = mã chữ ký.
  Trong máy: 1600 file mỗi task (40 người × 40 chữ ký). Ví dụ dòng Task 2: `3236 5028 17638839 0 1260 400 351`.
- Button status: 0 = nhấc bút (pen-up), 1 = chạm (pen-down). Dữ liệu có ghi cả điểm lúc nhấc bút.
- Thu thập bằng bảng WACOM Intuos. **Phiên 1**: 10 chữ ký thật; **phiên 2**: 10 chữ ký nữa, cách
  phiên 1 ít nhất một tuần.
- Người đóng góp **tự nghĩ ra chữ ký mới** (không dùng chữ ký thật để bảo vệ riêng tư) và tập cho
  ổn định cả hình dạng lẫn động học.
- Chữ ký giả: ít nhất 4 người khác giả mạo mỗi người. Người giả được xem lại quá trình ký trên màn
  hình (thấy cả thứ tự nét và tốc độ) và tập trước.
- Ngôn ngữ: chủ yếu tiếng Anh hoặc tiếng Trung.

Handbook ch.10 nêu thêm lý do bộ này khó: người ký dùng bút không để lại nét (không có phản hồi
thị giác), chữ ký là tự nghĩ ra, người giả bắt chước cả động học, và giữa dữ liệu đăng ký với dữ
liệu kiểm tra cách nhau ít nhất một tuần.

## 3. Giao thức đánh giá (phải làm đúng để so được)

Cho mỗi người `u` trong 40 người, chạy **10 lượt (trial)**:

1. **Đăng ký:** chọn ngẫu nhiên **5 chữ ký thật** trong S1–S10 (phiên 1). Mỗi lượt một tập 5 khác nhau.
   Không dùng chữ ký giả khi đăng ký.
2. **Kiểm tra:**
   - 10 chữ ký thật S11–S20 (phiên 2);
   - 20 chữ ký giả skilled S21–S40;
   - 20 chữ ký giả random: chữ ký thật của 20 người khác, chọn ngẫu nhiên.
3. Hệ thống trả về **điểm tương đồng trong [0, 1]**, càng lớn càng giống người đã đăng ký.
4. Tính FAR, FRR theo ngưỡng, lấy **EER** riêng cho skilled và cho random.
5. Báo cáo **trung bình, độ lệch chuẩn (SD) và giá trị lớn nhất** của EER trên mọi người và mọi lượt.

Ban tổ chức dùng cùng một tập ngẫu nhiên cho mọi đội. Đồ án làm tương tự: sinh danh sách lượt một
lần với seed cố định, lưu ra file (ví dụ `results/svc2004_trials.json`) và mọi hệ thống đọc chung
file đó.

**Cách hiểu cách tính EER.** Bảng kết quả có cột *min* = 0.00% và *max* lên tới 95%, nên EER được
tính **cho từng (người, lượt)**: 10 điểm thật so với 20 điểm giả. Như vậy mỗi người có ngưỡng
riêng, chọn sau khi biết kết quả (a posteriori). Đây là cách hiểu của nhóm, bài báo không ghi
công thức. Để so với SVC2004 thì dùng đúng cách này. Báo cáo thêm EER với **ngưỡng chung**
(gộp mọi người) để thấy hệ thống có dùng được trong thực tế không.

Các đội được phép dùng chữ ký thật của người khác để cải thiện hệ thống (ví dụ học trước tham số
chuẩn hóa). Đồ án cũng được phép làm vậy, nhưng phải tránh chọn siêu tham số trên chính tập đang
báo cáo (xem mục 6).

## 4. Đội tham gia và phương pháp đã biết

Có 15 đội nộp bài cho Task 1 và 12 đội cho Task 2, tất cả từ trường đại học, đến từ 9 nước. Chín
đội xin ẩn danh. Các đội được biết tên:

| Đội | Đơn vị | Phương pháp (nguồn) |
|---|---|---|
| 6 | Sabanci University (Kholmatov, Yanikoglu) | **DTW**: căn test với từng chữ ký tham chiếu; lấy khoảng cách tới mẫu gần nhất, xa nhất và mẫu đại diện (template), chia cho giá trị trung bình tương ứng trong tập tham chiếu → vector 3 chiều → bộ phân lớp tuyến tính sau PCA. Không chuẩn hóa lại mẫu (giữ thông tin tốc độ). Nguồn: tóm tắt bài *Pattern Recognition Letters* 26(15), 2005 trên kho của Sabanci; Handbook ch.10 [43]. |
| 19 (a, b, c) | Universidad Politécnica de Madrid (Fierrez-Aguilar, Ortega-Garcia) | **HMM** trên hàm thời gian (3 biến thể). Handbook ch.10 xác nhận hệ thống HMM của nhóm xếp **nhất với random** và **nhì với skilled**. |
| 24 | Fraunhofer, Đức | Không rõ |
| 26 | SUNY Buffalo, Mỹ | Không rõ |
| 29 | INT, Pháp (Ly Van, Garcia-Salicetti, Dorizzi) | Không rõ trong bài (nhóm này nổi tiếng với HMM) |
| 3 | V. Chandran, Úc | Không rõ |

Trên trang kết quả, mã bài nộp có dạng `1xx` cho Task 1 và `2xx` cho Task 2 (ví dụ 106 và 206 đều
là đội 6).

## 5. Kết quả công bố

### 5.1 Trên 40 người public (tập "training" của cuộc thi): **đây là số để so trực tiếp**

Nguồn: https://cse.hkust.edu.hk/svc2004/results-EER1.html và results-EER2.html. Hai trang đã
được lưu vào `papers/SVC2004_results-EER1.html` và `papers/SVC2004_results-EER2.html`, và mọi số
bên dưới đã được dò lại với hai file đó. Cột *min* bằng 0.00% ở mọi dòng nên được bỏ khỏi bảng.

**Task 1 (40 người), EER %:**

| Bài nộp | Skilled TB | SD | Max | Random TB | SD | Max |
|---|---|---|---|---|---|---|
| 106 (đội 6, DTW) | **5.50** | 7.73 | 30.00 | 3.65 | 4.80 | 40.00 |
| 126 | 6.45 | 10.41 | 50.00 | 3.49 | 4.53 | 29.63 |
| 124 | 7.33 | 7.71 | 35.00 | 2.93 | 3.72 | 20.00 |
| 115 | 9.80 | 13.90 | 70.00 | 2.90 | 3.60 | 20.00 |
| 114 | 11.10 | 11.11 | 50.00 | 3.36 | 4.36 | 20.00 |
| 119c (đội 19, HMM) | 11.98 | 17.65 | 95.00 | **2.87** | 3.68 | 16.67 |
| 119b | 11.99 | 17.66 | 95.00 | 2.88 | 3.68 | 16.67 |
| 118 | 14.34 | 16.11 | 90.00 | 4.29 | 5.45 | 30.00 |
| 119a | 14.91 | 18.98 | 96.67 | 2.90 | 3.64 | 15.00 |
| 116 | 15.67 | 13.24 | 60.00 | 2.89 | 3.64 | 20.00 |
| 117 | 16.45 | 11.79 | 60.00 | 4.66 | 5.22 | 40.00 |
| 104 | 18.99 | 13.95 | 56.52 | 11.57 | 13.28 | 70.00 |
| 103 | 25.83 | 22.11 | 95.00 | 6.58 | 9.20 | 55.00 |
| 112 | 31.32 | 18.09 | 85.00 | 11.67 | 9.58 | 41.43 |

**Task 2 (40 người), EER %:**

| Bài nộp | Skilled TB | SD | Max | Random TB | SD | Max |
|---|---|---|---|---|---|---|
| 219b (đội 19, HMM) | **6.90** | 9.45 | 50.00 | **3.02** | 3.65 | 15.00 |
| 219c | 6.91 | 9.42 | 50.00 | 3.02 | 3.65 | 15.00 |
| 206 (đội 6, DTW) | 6.96 | 11.76 | 65.00 | 3.47 | 4.23 | 20.00 |
| 229 | 7.64 | 12.62 | 60.00 | 4.45 | 6.84 | 50.00 |
| 219a | 8.90 | 11.72 | 71.00 | 3.08 | 3.74 | 15.00 |
| 214 | 11.29 | 13.47 | 70.00 | 4.41 | 5.35 | 28.57 |
| 218 | 15.36 | 13.88 | 60.00 | 6.39 | 7.03 | 45.00 |
| 217 | 19.00 | 14.43 | 70.00 | 4.29 | 4.69 | 30.00 |
| 203 | 20.01 | 18.44 | 76.19 | 5.07 | 8.13 | 44.44 |
| 204 | 21.89 | 17.05 | 73.33 | 8.75 | 9.71 | 48.72 |

### 5.2 Trên 60 người ẩn (Bảng 2, 3 trong bài báo): chỉ để tham khảo

Tập này không công bố, nên đồ án **không** so trực tiếp với các số này được.

| Đội | T1 skilled | T1 random | T2 skilled | T2 random |
|---|---|---|---|---|
| 6 | **2.84** | 2.79 | **2.89** | 2.51 |
| 19b | 5.88 | 2.12 | 5.01 | 1.77 |
| 19a | 6.88 | 2.18 | 5.91 | **1.70** |
| 24 | 4.37 | **1.85** | – | – |
| 26 | 5.79 | 5.11 | – | – |

### 5.3 Nhận xét

- Tập 40 người public **khó hơn** tập ẩn: đội 6 đạt 5.50% thay vì 2.84% (Task 1).
- SD rất lớn và có người EER tới 95%: độ khó khác nhau nhiều giữa các người. Tác giả cho rằng một
  phần do chữ ký là tự nghĩ ra, chưa ổn định như chữ ký thật.
- Trên tập ẩn, Task 1 (chỉ có tọa độ) tốt hơn Task 2 một chút. Tác giả nghi pressure và góc bút
  kém ổn định trong cách thu thập này, chứ không kết luận chúng vô ích.
- DTW (đội 6) mạnh nhất với skilled. HMM (đội 19) mạnh nhất với random: hai phương pháp bù nhau,
  nên ghép điểm (fusion) đáng thử, như Handbook ch.10 đã làm.

## 6. Kế hoạch so sánh của đồ án

**Mục tiêu:** chạy các hệ thống theo đúng giao thức mục 3 trên Task 1 và Task 2, rồi điền vào bảng:

| Hệ thống | T1 skilled TB / SD / Max | T1 random | T2 skilled | T2 random | So với |
|---|---|---|---|---|---|
| DTW (kiểu đội 6) | | | | | 106 / 206 |
| HMM (theo Handbook ch.10) | | | | | 119x / 219x |
| Đặc trưng toàn cục + Parzen | | | | | (Handbook) |
| Ghép DTW + HMM (+ toàn cục) | | | | | đội tốt nhất |

**Tránh "tối ưu trên tập test":** 40 người vừa là toàn bộ dữ liệu vừa là tập báo cáo. Mọi lựa chọn
(số trạng thái HMM, số đặc trưng toàn cục, trọng số fusion, cửa sổ DTW...) phải chọn bằng
**cross-validation theo người**, ví dụ 4 fold × 10 người: chọn trên 30 người, báo cáo trên 10
người còn lại, xoay vòng cho đủ 40. Cách khác: chọn trên Task 1 rồi áp dụng nguyên cho Task 2.
Nếu chỉnh trực tiếp trên 40 người thì phải ghi rõ trong báo cáo là kết quả lạc quan.

**Khác biệt cần ghi trong báo cáo:** số của các đội là chương trình nộp mù (blind) trước khi thấy
kết quả. Đồ án chạy sau khi biết dữ liệu nên chỉ "tương đương giao thức", không phải điều kiện
thi giống hệt.
