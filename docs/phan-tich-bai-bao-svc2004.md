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

| Tiêu chí | SVC2004 |
|---|---|
| Tải dữ liệu | Có sẵn công khai cho nghiên cứu, đã có trong `dataset/Task1`, `dataset/Task2` |
| Giao thức đánh giá | Cố định, do ban tổ chức đặt ra, mọi đội dùng chung |
| Số liệu để so | **Có bảng EER của từng đội trên đúng 40 người public** |
| Phương pháp tham chiếu | DTW (đội thắng), HMM (Fierrez, mô tả trong Handbook ch.10) |

Với SVC2004 chỉ có 40 người, các phương pháp cổ điển (DTW, HMM, đặc trưng toàn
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

## 6. Kết quả so sánh của đồ án

Cập nhật 28/12/2026 từ lần chạy đầy đủ trên Kaggle (`results/svc2004_20261226_1606_svc2004/`,
`QUICK = False`, 40 người × 10 lượt). Mục 6.1–6.4 là bản gốc; bản cải tiến ngày 28/12 ở mục 6.5. Siêu tham số chọn bằng **CV 4 fold theo người**, tiêu chí
EER skilled. EER tính theo từng (người, lượt), ngưỡng riêng a posteriori, giống cách đọc bảng
mục 5.1. File lượt thử `svc2004_trials.json` seed 2004 dùng chung cho mọi hệ thống.

### 6.1 Bảng kết quả (EER %)

Ô skilled / random ghi **TB / SD / Max**. Cột so sánh là số công bố trên cùng 40 người public.

| Hệ thống | T1 skilled | T1 random | T2 skilled | T2 random | So với |
|---|---|---|---|---|---|
| DTW (nhóm, CV) | **10.61 / 14.69 / 90.00** | **0.02 / 0.38 / 7.50** | **7.26 / 9.01 / 40.00** | **0.22 / 1.38 / 10.00** | 106: 5.50 / 3.65 · 206: 6.96 / 3.47 |
| HMM (nhóm, CV) | 14.28 / 19.35 / 92.50 | 0.86 / 3.16 / 30.00 | 8.96 / 10.12 / 60.00 | 0.56 / 2.20 / 10.00 | 119b: 11.99 / 2.88 · 219b: 6.90 / 3.02 |
| Đặc trưng toàn cục + Parzen | 19.06 / 16.83 / 80.00 | 1.19 / 3.76 / 32.50 | 22.11 / 19.74 / 82.50 | 2.67 / 5.19 / 27.50 | Handbook, không có số SVC2004 |
| Ghép DTW + HMM | 11.19 / 16.08 / 90.00 | 0.02 / 0.38 / 7.50 | 7.34 / 8.94 / 40.00 | 0.24 / 1.43 / 10.00 | đội tốt nhất T1: 5.50 / 2.87 · T2: 6.90 / 3.02 |
| Ghép DTW + HMM + toàn cục | 11.19 / 16.08 / 90.00 | 0.02 / 0.38 / 7.50 | 7.72 / 8.85 / 40.00 | 0.26 / 1.57 / 10.00 | như trên |

Tham số CV chọn được:

- DTW Task 1: `hb12`, band 0.1; 3/4 fold dùng khoảng cách tới mẫu gần nhất (`min`), 1 fold dùng `mean3`.
- DTW Task 2: `dxdy+p`, chủ yếu không ràng buộc band, `scoring = min`.
- HMM Task 1: 4 trạng thái × 32 Gauss hoặc 2 × 64. HMM Task 2: cả 4 fold chọn 1 trạng thái × 64 Gauss.

EER với **một ngưỡng chung** cho mọi người (khó hơn, gần triển khai thật hơn):

| Hệ thống | T1 skilled / random | T2 skilled / random |
|---|---|---|
| DTW | 17.30 / 2.63 | 14.45 / 1.55 |
| HMM | 26.34 / 10.95 | 18.20 / 4.90 |
| Toàn cục | 31.40 / 8.58 | 39.08 / 33.35 |
| Ghép DTW + HMM | 29.85 / 2.66 | 14.23 / 3.10 |

Cột ngưỡng chung của bảng ghép kém tin cậy vì mỗi fold chuẩn hóa điểm theo thang riêng.

### 6.2 Ablation đầu vào của DTW (skilled TB, %)

| Bộ hàm | Task 1 | Task 2 |
|---|---|---|
| `xy` | 17.73 | 19.03 |
| `dxdy` | 12.02 | 9.84 |
| `xy+dxdy` | 11.79 | 10.49 |
| `hb12` | **10.61** | 12.48 |
| `hb14` (thêm áp lực) | – | 8.51 |
| `dxdy+p` | – | **7.26** |
| `dxdy+p+angle` | – | 9.78 |

Giữ điểm nhấc bút tốt hơn bỏ: Task 1 `hb12` 10.61 so với 11.96; Task 2 `dxdy+p` 6.99 so với 7.42
khi CV riêng từng biến thể. Kiểu đội 6 (`team6`) Task 2 skilled 9.12, kém bản `min` đang dùng ở
bảng chính.

### 6.3 Nhận xét

- **DTW thắng HMM** trên cả hai task, skilled lẫn random. Khoảng cách lớn nhất ở Task 1 skilled
  (10.61 so với 14.28). Khớp với việc chỉ có 5 mẫu đăng ký: so khớp với từng mẫu lợi hơn mô hình
  thống kê.
- **Skilled khó hơn random rất nhiều.** Random gần như tách được khi chấm ngưỡng riêng từng lượt.
- **Áp lực giúp Task 2**; góc bút làm xấu đi, khớp nhận xét mục 5.3 rằng azimuth / altitude kém
  ổn định trên bộ thu này.
- **Ghép điểm không vượt DTW đơn.** CV thường dồn trọng số gần hết về DTW vì HMM đang yếu hơn
  trên cả skilled lẫn random. Kỳ vọng Handbook (DTW mạnh skilled, HMM mạnh random, ghép bù nhau)
  chưa hiện ra trên lần chạy này.
- SD lớn và Max tới 90–92% giống bảng cuộc thi: vài người rất khó, kéo trung bình lên.

### 6.4 So với bài báo: gần ở đâu, lệch ở đâu

So với **40 người public** (mục 5.1), không so với tập 60 người ẩn (mục 5.2).

**Gần:**

- DTW Task 2 skilled 7.26% so với 6.96% của đội 6 — ô sát nhất.
- HMM Task 2 skilled 8.96% cùng vùng đội 19a (8.90%), vẫn kém bản tốt nhất 6.90%.
- HMM Task 1 skilled 14.28% gần 11.99% của đội 19.
- Task 1, DTW mạnh hơn HMM trên skilled, giống bảng SVC2004 (5.50 so với 11.99).
- Xu hướng skilled khó hơn random, SD lớn, Max cao.

**Chưa gần:**

- DTW Task 1 skilled 10.61% so với 5.50% của đội 6; nhóm đang ở khoảng đội giữa bảng.
- Task 2, bài báo có HMM nhỉnh hơn DTW một chút (6.90 so với 6.96). Thực nghiệm nhóm vẫn để DTW đứng trên.
- Random của mọi hệ thống nhóm thấp hơn bảng cuộc thi rất nhiều (DTW Task 1: 0.02 so với 3.65).
  Ngưỡng chung đưa DTW Task 1 random về 2.63, gần 3.65 hơn, nhưng skilled lại xa hơn.
- Bài báo: HMM mạnh nhất với random. Thực nghiệm này DTW vẫn tốt hơn HMM cả trên random.

**Lý do lệch cần ghi trong báo cáo:**

1. Số của các đội là chương trình nộp mù. Đồ án chạy sau khi đã biết dữ liệu, nên chỉ tương đương
   giao thức.
2. Ban tổ chức dùng chung một tập random cho mọi đội; tập đó không công bố. Nhóm sinh lại bằng
   seed 2004, nên EER random không đặt cạnh số ~3% một cách chặt chẽ.
3. DTW chưa phải bản gốc đội 6: bảng chính đang thắng nhờ khoảng cách mẫu gần nhất, còn `team6`
   kém hơn. HMM dùng hiệp phương sai đường chéo và 5 mẫu; Task 2 CV chọn 1 trạng thái.
4. Task 1 của nhóm còn thiếu so với đội thắng: chỉ `xy` cho skilled 17.73%.

**Tránh "tối ưu trên tập test":** đã chọn tham số bằng CV 4 fold theo người. Nếu lấy bộ tham số
tốt nhất trên cả 40 người thì kết quả sẽ lạc quan hơn số CV ở bảng 6.1.

Kế hoạch gốc của mục này (điền bảng, CV theo người, ghi khác biệt với điều kiện thi) đã thực hiện
xong với lần chạy 26/12/2026.

### 6.5 Bản cải tiến (v2)

Chạy đủ trên Kaggle ngày 28/12/2026 (`results/svc2004_20261228_1250_svc2004/`), cùng lượt thử và cùng 4 fold theo
người với mục 6.1. Cấu hình chọn trên người train theo trung bình của EER skilled theo lượt và EER skilled ngưỡng
chung (bản gốc chỉ dùng EER theo lượt). Ô ghi **TB / SD / Max** (EER %):

| Hệ thống | T1 skilled | T1 random | T2 skilled | T2 random |
|---|---|---|---|---|
| DTW v2 | 8.92 / 13.08 / 82.50 | 0.18 / 1.20 / 10.00 | 6.37 / 9.29 / 47.50 | 0.19 / 1.17 / 7.50 |
| HMM v2 | 13.49 / 16.94 / 80.00 | 0.22 / 1.31 / 10.00 | 8.87 / 8.87 / 50.00 | 0.14 / 1.09 / 10.00 |
| **Ghép v2 (DTW + HMM)** | **8.77 / 13.69 / 80.00** | 0.06 / 0.65 / 7.50 | **5.43 / 8.28 / 40.00** | 0.07 / 0.75 / 7.50 |

Thay đổi so với bản gốc: skilled TB kèm khoảng tin cậy 95% (bootstrap theo người), và EER skilled với một ngưỡng chung:

| Hệ thống | T1 skilled TB | T1 ngưỡng chung | T2 skilled TB | T2 ngưỡng chung |
|---|---|---|---|---|
| DTW | −1.69 [−3.71, +0.11] | 17.30 → 15.90 | −0.89 [−1.83, −0.04] | 14.45 → 11.65 |
| HMM | −0.78 [−3.06, +1.58] | 26.34 → 18.00 | −0.09 [−2.44, +2.16] | 18.20 → 13.58 |
| Ghép DTW + HMM | −2.42 [−4.41, −0.71] | 29.85 → 14.87 | −1.91 [−3.41, −0.59] | 14.22 → 10.62 |

**Nhận xét:**

- Ghép v2 giảm rõ ở cả hai task (khoảng tin cậy không chứa 0) và có EER skilled thấp hơn DTW đơn, khác nhận xét về
  bản gốc ở mục 6.3.
- DTW v2 Task 1 và HMM v2 cả hai task: chưa kết luận được là giảm EER theo lượt. HMM v2 lợi chủ yếu ở ngưỡng chung.
- Ngưỡng chung của ghép bản gốc kém tin cậy (mục 6.1). Mốc so công bằng hơn là DTW bản gốc: Task 1 17.30 → 14.87,
  Task 2 14.45 → 10.62.
- So với đội tốt nhất trên 40 người public (skilled TB): Task 1 8.77, vẫn kém 5.50 của đội 6; Task 2 5.43, thấp hơn
  6.90 của đội 19. Không nên viết là "thắng" cuộc thi, vì các lý do ở mục 6.4 và hai điểm dưới đây.

**Khác biệt cần ghi trong báo cáo:**

1. Bản v2 học trọng số từ cả chữ ký giả skilled của người train; bản gốc chỉ dùng chúng để chọn tham số. Người trong
   fold kiểm tra không được dùng để học.
2. Các cấu hình ứng viên được nghĩ ra sau khi đã xem kết quả trên chính 40 người này, nên số v2 có thể hơi lạc quan.
3. Lưới HMM v2 đã rút còn 8 trạng thái × 32 Gauss để kịp thời gian chạy.

Cách làm chi tiết: `docs/huong-dan-code-svc2004.md` mục 6.1.
