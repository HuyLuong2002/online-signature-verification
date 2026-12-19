# Tóm tắt lý thuyết: Handbook of Biometrics, chương 10 *On-Line Signature Verification*

> J. Fierrez, J. Ortega-Garcia, "On-Line Signature Verification", trong A. K. Jain, P. Flynn,
> A. A. Ross (eds.), *Handbook of Biometrics*, Springer, 2008, ch. 10, pp. 189–209.
>
> File: `papers/Fierrez2008_Handbook_of_Biometrics_Ch10_OnLine_Signature_Verification.pdf`
> (trích trang 189–209 từ bản sách nhóm đang có).

Hai tác giả là đội 19 của SVC2004 (xem `docs/phan-tich-bai-bao-svc2004.md`). Chương này là phần
lý thuyết và mô tả phương pháp. Số liệu để so sánh lấy từ bài SVC2004.

---

## 1. Bài toán

- **Xác thực chữ ký online:** dùng các hàm theo thời gian của quá trình ký (tọa độ, áp lực, góc
  bút...) ghi bằng bảng số hóa hoặc màn hình cảm ứng. Offline chỉ dùng ảnh tĩnh của chữ ký.
- **Khó vì:** biến thiên trong cùng một người lớn, còn chữ ký giả có thể rất giống chữ ký thật.
  Thêm vào đó, không phải ai cũng ký ổn định, chữ ký thay đổi theo thời gian, và kẻ giả mạo có thể
  biết trước hình dạng chữ ký.
- **Hai loại kẻ giả mạo:**
  - *random forgery*: kẻ giả không biết gì về chữ ký đích, dùng chữ ký của chính mình;
  - *skilled forgery*: kẻ giả biết hình dạng (và có thể cả động học) của chữ ký đích rồi bắt chước.

## 2. Kiến trúc chung của hệ thống (Hình 10.2)

Thu nhận → tiền xử lý → trích đặc trưng → đăng ký (enrollment) hoặc so khớp → chuẩn hóa điểm → quyết định.

### 2.1 Thu nhận và tiền xử lý
- Thiết bị thường lấy mẫu 100–200 điểm/giây. Chuyển động tay hầu như không vượt quá 20–30 Hz, nên
  tần số này đủ chi tiết.
- Tiền xử lý hay gặp: lọc nhiễu (cửa sổ Gauss) và lấy mẫu lại cho các điểm cách đều nhau. Một số hệ
  thống **không** lấy mẫu lại vì làm mất thông tin tốc độ; hệ thống thắng SVC2004 [43] là một ví dụ.

### 2.2 Trích đặc trưng: hai họ
- **Feature-based (đặc trưng toàn cục):** cả chữ ký thành một vector cố định, ví dụ thời gian ký,
  số lần nhấc bút, vận tốc trung bình, các tỉ lệ kích thước...
- **Function-based (hàm thời gian):** giữ chuỗi theo thời gian của các đại lượng cục bộ: vị trí, vận
  tốc, gia tốc, áp lực...
- Theo truyền thống function-based cho kết quả tốt hơn. Một số nghiên cứu gần đây cho thấy
  feature-based cạnh tranh được trong vài tình huống.
- Bộ đặc trưng có thể chọn một lần trong giai đoạn phát triển, hoặc chọn riêng cho từng người lúc
  đăng ký. Chọn riêng hợp lý hơn vì người với người khác nhau nhiều, nhưng mỗi người lại có quá ít
  dữ liệu.

### 2.3 Đăng ký
- **Reference-based:** lưu từng chữ ký đăng ký làm mẫu. Khi kiểm tra, so với từng mẫu rồi gộp
  điểm. Phương pháp tiêu biểu là DTW.
- **Model-based:** từ các chữ ký đăng ký ước lượng một mô hình thống kê cho người đó, tiêu biểu là
  HMM. Cần khoảng **4–6 chữ ký** mới chạy ổn.
- Khi có ít mẫu, reference-based phù hợp hơn. Khoảng **5 chữ ký đăng ký** được coi là điểm cân bằng
  giữa chi phí và độ chính xác; SVC2004 dùng đúng 5.
- Chữ ký thay đổi theo thời gian. Có thể giảm ảnh hưởng bằng cách đăng ký với chữ ký từ nhiều phiên,
  hoặc cập nhật mẫu dần (template adaptation).

### 2.4 Tính độ tương đồng
- **Căn chỉnh trước (pre-alignment):** với reference-based thì căn theo hình dạng (dịch, xoay); với
  model-based thì đưa về một hệ quy chiếu chung (lấy tâm khối hoặc điểm đầu làm gốc, co về khung cố
  định).
- **Feature-based:** khoảng cách Euclid, Euclid có trọng số, Mahalanobis giữa các vector; hoặc mô
  hình mật độ như **cửa sổ Parzen**.
- **Function-based cục bộ (local):** so khớp đàn hồi trực tiếp hai chuỗi bằng **DTW** (Hình 10.3 trái).
- **Function-based vùng (regional):** chuỗi được mô tả theo từng đoạn rồi mô hình hóa bằng **HMM**
  (Hình 10.3 phải).

### 2.5 Chuẩn hóa điểm
- Đưa điểm về [0, 1] trước khi so ngưỡng. Bước này bắt buộc khi muốn ghép nhiều bộ so khớp với nhau.
- Hình 10.4 vẽ phân bố điểm của từng người trong **tập phát triển SVC2004** với hệ thống HMM: vùng
  điểm thật và giả lệch nhau rất nhiều giữa các người. Vì vậy cần **chuẩn hóa theo người** hoặc
  dùng **ngưỡng theo người**.

## 3. Cơ sở dữ liệu (mục 10.3.2)

- **MCYT:** 330 người, 25 thật + 25 giả skilled mỗi người, WACOM Intuos 100 Hz. Phải xin giấy phép.
- **SVC2004:** tập phát triển gồm 40 bộ, mỗi bộ 20 thật (2 phiên) + 20 giả skilled của 5 người khác,
  tải được từ trang cuộc thi. Bốn lý do khó: không có phản hồi thị giác khi ký, chữ ký là tự nghĩ
  ra, người giả bắt chước cả động học, phiên đăng ký và phiên kiểm tra cách nhau ít nhất một tuần.
- Chương 25 của cùng cuốn sách (cơ sở dữ liệu sinh trắc) cũng ghi SVC2004 là dữ liệu chữ ký online
  có sẵn cho nhà nghiên cứu: 2 task × 1600 chữ ký.

## 4. Nghiên cứu tình huống (mục 10.4): ghép đặc trưng toàn cục và hàm thời gian

Đây là phần nhóm sẽ cài đặt lại trên SVC2004.

### 4.1 Hệ thống đặc trưng toàn cục (feature-based)
- **100 đặc trưng toàn cục** (Bảng 10.1), xếp hạng theo khả năng phân biệt người. Vài đặc trưng đứng
  đầu: tổng thời gian ký, số lần nhấc bút, số lần đổi dấu của dx/dt và dy/dt, jerk trung bình, độ
  lệch chuẩn của gia tốc và vận tốc theo trục y...
- **Xếp hạng:** với mỗi đặc trưng, tính khoảng cách Mahalanobis giữa trung bình của từng người và
  phân bố chung của mọi người, rồi lấy tổng chênh lệch giữa các cặp người (công thức 10.1).
- **So khớp:** ước lượng mật độ xác suất của người đó bằng **cửa sổ Parzen Gauss** từ các vector
  đăng ký. Điểm = mật độ tại vector của chữ ký kiểm tra.
- **Lưu ý:** một số đặc trưng dùng quỹ đạo lúc nhấc bút. SVC2004 có ghi điểm pen-up (button = 0)
  nên dùng được. Một số đặc trưng không bất biến với xoay hay co giãn, nên phải căn chỉnh trước.

### 4.2 Hệ thống hàm thời gian (function-based, HMM)
- **Tiền xử lý:** trừ tâm khối, rồi xoay theo góc tiếp tuyến trung bình của quỹ đạo.
- **7 hàm thời gian:** x, y, áp lực p, góc tiếp tuyến θ, độ lớn vận tốc v, log bán kính cong ρ, độ
  lớn gia tốc a. Thêm **đạo hàm bậc 1** của cả 7 hàm là **14 hàm**. Mỗi hàm được chuẩn hóa về trung
  bình 0, độ lệch chuẩn 1 cho từng lần xác thực.
  - Task 1 không có áp lực, nên còn 6 hàm, tức 12 hàm sau khi thêm đạo hàm.
- **Mô hình:** HMM trái sang phải, **không cho nhảy cóc trạng thái**, xác suất phát xạ là hỗn hợp
  Gauss nhiều chiều (GMM). Mỗi người một HMM, học từ các chữ ký đăng ký.
- **Điểm:** log-likelihood của chữ ký kiểm tra chia cho số điểm của nó (log p(O|λ) / Ns).
- Hệ thống này đã được nộp vào SVC2004: xếp nhất với random và nhì với skilled khi dùng cả tọa độ
  và áp lực. Chỉ thua đội thắng, vốn dùng DTW. Các tác giả cũng nêu rằng HMM vượt DTW khi có đủ chữ
  ký huấn luyện.

### 4.3 Thí nghiệm của chương (trên MCYT, không phải SVC2004)
- 330 người. Đăng ký bằng 5 hoặc 20 chữ ký. Random forgery lấy 1 chữ ký của mỗi người còn lại.
- **Kết quả định tính** (Hình 10.7 chỉ có đồ thị, không có bảng số):
  - đăng ký 5 chữ ký: đặc trưng toàn cục tốt hơn HMM;
  - đăng ký 20 chữ ký: HMM tốt hơn;
  - hai hệ thống bù nhau. Quy tắc **max** tốt khi ít mẫu, quy tắc **sum** tốt khi nhiều mẫu;
  - dùng **40 đặc trưng toàn cục đầu bảng** cho hệ thống ghép chạy tốt ở cả 4 điều kiện.

## 5. Ánh xạ sang công việc của đồ án

| Mục trong chương | Việc cần làm | Code |
|---|---|---|
| 2.1, 4.2 tiền xử lý | Trừ tâm khối, xoay theo góc tiếp tuyến trung bình; xử lý điểm pen-up | `src/svc_data.py` (mới) |
| 4.2 hàm thời gian | 14 hàm (Task 2) / 12 hàm (Task 1) + chuẩn hóa z | tận dụng `src/time_functions.py` |
| 2.4 DTW + hệ thống đội 6 | DTW so với từng mẫu, chuẩn hóa theo thống kê tập tham chiếu | tận dụng `src/dtw_baseline.py` |
| 4.2 HMM | HMM trái sang phải, GMM, điểm log-lik / Ns | `src/hmm_system.py` (mới, dùng `hmmlearn`) |
| 4.1 đặc trưng toàn cục | Tính được bao nhiêu đặc trưng trong Bảng 10.1 thì tính; xếp hạng; Parzen | `src/global_features.py` (mới) |
| 2.5 chuẩn hóa, 4.3 fusion | Đưa điểm về [0, 1]; ghép max/sum; chuẩn hóa theo người | `src/fusion.py` (mới) |
| Giao thức SVC2004 | 10 lượt × 5 mẫu đăng ký, EER theo (người, lượt), TB/SD/Max | tận dụng `src/evaluation.py` |

## 6. Các vấn đề mở mà chương nêu (dùng cho phần kết luận)

Hành vi ký khác nhau rất nhiều giữa người với người, nên đặc trưng, mô hình và chuẩn hóa điểm
riêng cho từng người là hợp lý. Chữ ký còn thay đổi theo thời gian (giải pháp: đăng ký nhiều phiên,
cập nhật mẫu). Các hướng tiếp theo: nhận dạng đa mức, hiểu rõ hơn đặc trưng nào chống được kẻ giả
mạo, và quan hệ giữa độ phức tạp của chữ ký với độ chính xác.
