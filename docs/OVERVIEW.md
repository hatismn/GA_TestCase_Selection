# Giới thiệu nhanh đồ án: Chọn ca kiểm thử phần mềm bằng Giải thuật Di truyền

> **Tài liệu này dành cho ai?**  
> Dành cho bất kỳ ai — kể cả người **chưa từng nghe qua Giải thuật Di truyền (GA) hay kiểm thử hồi quy** — đọc xong trong 3 phút là hiểu ngay: đề tài này giải quyết vấn đề gì trong thực tế, cách nó hoạt động ra sao và kết quả đạt được ấn tượng như thế nào.

---

## 1. Đề tài này giải quyết vấn đề gì trong thực tế?

Hãy tưởng tượng một công ty phần mềm vừa sửa một vài dòng code và sắp phát hành bản cập nhật mới. Trước khi đưa ra cho người dùng, họ cần chạy **bộ kiểm thử (Test Suite)** gồm hàng trăm đến hàng nghìn kịch bản kiểm tra (Test Case) để chắc chắn bản sửa lỗi không làm hỏng các tính năng cũ.

**Vấn đề thực tế:**
- Chạy **toàn bộ** bộ kiểm thử tốn quá nhiều thời gian (có khi mất hàng giờ), trong khi nhóm phát triển chỉ có một **ngân sách thời gian giới hạn $T_{max}$** (ví dụ: chỉ được phép chạy tối đa **20%** thời gian bình thường).
- Nếu cắt bớt test case một cách tùy tiện, có nguy cơ bỏ sót lỗi nghiêm trọng hoặc bỏ quên nhiều đoạn mã quan trọng chưa được kiểm tra.

**Câu hỏi cốt lõi của đồ án:**  
> *"Khi chỉ có 20%, 40%, 60% hoặc 80% quỹ thời gian, làm sao chọn ra một tập con các ca kiểm thử **vừa chạy kịp giờ**, vừa **phủ được nhiều mã nguồn nhất** và **bắt được nhiều lỗi nhất**?"*

---

## 2. Tại sao cách chọn "thông thường" lại chưa đủ tốt?

Để dễ hình dung, hãy ví bài toán này như việc **xếp đồ vào một chiếc vali có giới hạn cân nặng ($T_{max}$)**:

1. **Chọn ngẫu nhiên (Random Selection):** Bốc đại các test case cho đến khi đầy giờ. Cách này nhanh nhưng "hên xui", kết quả dao động rất mạnh — lúc bắt được lỗi, lúc bỏ sót nặng.
2. **Chọn tham lam (Greedy Heuristic):** Xếp hạng từng test case xem test nào "đáng tiền" nhất (hiệu quả cao trên mỗi đơn vị thời gian) rồi nhặt dần từ trên xuống.
   - **Điểm yếu chí mạng của Greedy:** Nó nhìn từng test case *riêng lẻ* chứ không nhìn *tổng thể*. Rất dễ xảy ra chuyện 50 test case được chọn đều rất "ngon", nhưng hóa ra lại **kiểm tra trùng lặp đúng cùng một vùng code**, còn vùng code chứa lỗi lại bị bỏ trống!
3. **Giải thuật Di truyền (Genetic Algorithm — GA):** Lấy cảm hứng từ **tiến hóa tự nhiên** (chọn lọc, lai ghép, đột biến). Thay vì đánh giá từng test case riêng lẻ, GA đánh giá **cả một tập hợp (tổ hợp)** test case cùng lúc — nhờ đó nó tự phát hiện ra các test case *bổ trợ cho nhau*, loại bỏ sự trùng lặp để tối đa hóa tổng độ phủ và số lỗi bắt được.

---

## 3. Hệ thống hoạt động như thế nào? (Không cần hiểu sâu code)

Quy trình của Giải thuật Di truyền trong đồ án diễn ra qua 4 ý chính rất trực quan:

1. **Mã hóa phương án chọn:**  
   Mỗi phương án chọn test case là một dãy số `0` và `1` dài $N$ (với $N$ là tổng số test case): `1` nghĩa là **chọn chạy**, `0` nghĩa là **bỏ qua**.
2. **Chấm điểm một phương án (Hàm thích nghi — Fitness):**  
   Mỗi phương án được chấm trên thang điểm từ `0.0` đến `1.0` dựa trên **phép hợp tập hợp** (một đoạn mã hay một lỗi dù bị 10 test phủ trùng cũng chỉ tính 1 lần):
   $$Fitness(X) = 0.7 \times (\text{Tỷ lệ mã nguồn được phủ}) + 0.3 \times (\text{Tỷ lệ lỗi lịch sử bắt được})$$
3. **Giữ đúng giới hạn thời gian bằng "Toán tử sửa nghiệm" (Repair Operator):**  
   Trong quá trình lai ghép và đột biến, có thể sinh ra phương án chọn quá nhiều test case khiến tổng thời gian vượt quá $T_{max}$. Ngay lập tức, **Toán tử sửa nghiệm** sẽ tự động rút bớt các test case kém hiệu quả nhất (hiệu quả/thời gian thấp nhất) cho đến khi vừa khít ngân sách $T_{max}$. Nhờ vậy, **100% nghiệm trả ra đều hợp lệ**.
4. **Tiến hóa qua 100 thế hệ (với DEAP 1.4.3):**  
   Quần thể gồm 100 phương án sẽ thi đấu chọn lọc, lai ghép, đột biến và luôn giữ lại 2 phương án xuất sắc nhất (`HallOfFame(2)`) sang thế hệ sau. Sau 100 thế hệ, ta thu được bộ test case tinh gọn tối ưu nhất.

---

## 4. Dữ liệu kiểm chứng đến từ đâu?

Đồ án **không tự chế dữ liệu ngẫu nhiên**, mà sử dụng **4 chương trình C thực tế** từ kho benchmark học thuật quốc tế **SIR (Software-artifact Infrastructure Repository)** — bộ dữ liệu chuẩn trong khảo sát kinh điển của *Yoo & Harman (2012)*, trích xuất qua gói tái lập *SelectQA*:

| Chương trình | Mô tả ngắn | Số ca kiểm thử ($N$) | Số câu lệnh mã nguồn | Số lỗi thực tế |
| :--- | :--- | :---: | :---: | :---: |
| **`flex`** | Trình sinh bộ phân tích từ vựng (Unix) | 567 | 3.397 | 3 |
| **`sed`** | Trình chỉnh sửa văn bản theo luồng (Unix) | 360 | 2.435 | 6 |
| **`grep`** | Công cụ tìm kiếm chuỗi bằng biểu thức chính quy | 804 | 2.185 | 2 |
| **`gzip`** | Công cụ nén dữ liệu chuẩn GNU | 208 | 1.125 | 1 |

---

## 5. Kết quả thực nghiệm nổi bật (Trung bình 30 lần chạy độc lập)

Điểm ấn tượng nhất là ở **mức ngân sách thời gian eo hẹp nhất ($T_{max} = 20\%$)** — tức là **giảm 80% thời gian chạy kiểm thử** so với bộ gốc:

| Chương trình (`T_max = 20%`) | Thuật toán | Độ phủ mã nguồn (%) | Tỷ lệ bắt lỗi (%) | Điểm Fitness (Mean ± Std) | Nhận xét nhanh |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`sed`** | **GA (DEAP 1.4.3)** | **100.00%** | **100.00%** | **1.0000 ± 0.0000** | Đạt tối đa 100% chỉ với **18.3%** thời gian! |
| **`sed`** | Greedy Heuristic | 79.55% | 83.33% | 0.8068 ± 0.0000 | Bị bẫy phủ trùng, hụt ~20% độ phủ & bỏ sót lỗi |
| **`sed`** | Random Selection | 87.25% | 93.89% | 0.8924 ± 0.0607 | Dao động mạnh, không đáng tin cậy |
| **`grep`** | **GA (DEAP 1.4.3)** | **99.75%** | **100.00%** | **0.9982 ± 0.0011** | Gần như 100% độ phủ, bắt trọn lỗi |
| **`grep`** | Greedy Heuristic | 95.42% | 100.00% | 0.9680 ± 0.0000 | Thấp hơn GA >4% độ phủ |
| **`grep`** | Random Selection | 92.88% | 68.33% | 0.8552 ± 0.0734 | Bỏ sót tới >31% số lỗi! |
| **`flex`** | **GA (DEAP 1.4.3)** | **98.79%** | **100.00%** | **0.9916 ± 0.0002** | Chỉ dùng **14.4%** thời gian gốc |
| **`flex`** | Greedy Heuristic | 95.11% | 100.00% | 0.9658 ± 0.0000 | Thấp hơn GA ~3.7% độ phủ |
| **`gzip`** | **GA (DEAP 1.4.3)** | **97.96%** | **100.00%** | **0.9857 ± 0.0000** | Đạt 100% tuyệt đối ngay từ mức `T_max = 60%` |

*(Xem bảng đầy đủ cả 4 mức 20% / 40% / 60% / 80% tại [summary_results.md](../outputs/tables/summary_results.md) và các biểu đồ trực quan trong thư mục `outputs/figures/`).*

---

## 6. Cách tự trải nghiệm trực tiếp trong 10 giây

Dự án đi kèm một **ứng dụng web tương tác (Streamlit)** cho phép bạn tự chọn chương trình, kéo thanh trượt giới hạn thời gian $T_{max}$, đổi trọng số độ phủ/bắt lỗi và xem GA tiến hóa theo thời gian thực:

```bash
streamlit run app.py
```
