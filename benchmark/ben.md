# 5.6. Thực nghiệm đánh giá AI Agent

## 5.6.1. Mục tiêu và thiết kế bộ dữ liệu Benchmark

Bên cạnh việc đánh giá khả năng lựa chọn công cụ và sinh tham số trên từng mẫu độc lập của mô hình ngôn ngữ sau Fine-tuning tại mục 5.5, nhóm xây dựng bộ Benchmark nhằm đánh giá năng lực hoàn thành nhiệm vụ ở cấp độ tác tử (AI Agent) trong các tình huống tư vấn và lựa chọn linh kiện máy tính thực tế của hệ thống GearPC.

Thực nghiệm xem xét toàn bộ chuỗi xử lý nghiệp vụ từ đầu đến cuối, bao gồm nhận diện nhu cầu người dùng, lựa chọn và gọi công cụ phù hợp, truy xuất dữ liệu, duy trì trạng thái hội thoại qua nhiều lượt và tổng hợp câu trả lời có căn cứ. Thông qua đó, nhóm đánh giá sự phối hợp giữa mô hình ngôn ngữ lớn (LLM) với các thành phần điều phối và kiểm chứng tại tầng ứng dụng.

Bộ dữ liệu Benchmark gồm **60 kịch bản**, được tổ chức thành hai tập con: **Core Suite** (44 kịch bản về tìm kiếm, truy xuất thông tin, so sánh, nghiên cứu kỹ thuật và an toàn dữ liệu) và **Build PC Suite** (16 kịch bản về xây dựng cấu hình PC, làm rõ yêu cầu và điều chỉnh cấu hình qua nhiều lượt hội thoại). Mỗi kịch bản bao gồm một hoặc nhiều lượt tương tác, hành vi mong đợi và tập điều kiện kiểm tra kết quả xác định trước.

**Bảng 5.x: Phân nhóm kịch bản trong bộ dữ liệu Benchmark**

| Nhóm | Nội dung đánh giá | Số kịch bản |
|---|---|---:|
| S1 | Tìm kiếm sản phẩm | 8 |
| S2 | Truy xuất thông tin chi tiết sản phẩm | 6 |
| S3 | So sánh sản phẩm | 6 |
| S4 | Nghiên cứu thông tin kỹ thuật từ nguồn ngoài | 8 |
| S5 | Xây dựng cấu hình PC | 8 |
| S6 | Làm rõ yêu cầu và quản lý trạng thái | 7 |
| S7 | Độ tin cậy dữ liệu và xử lý tình huống đặc biệt | 8 |
| S8 | Hội thoại nhiều lượt | 9 |
| **Tổng cộng** | | **60** |

Khác với cách đánh giá chỉ so sánh độ tương đồng văn bản giữa câu trả lời sinh ra và câu trả lời mẫu, mỗi kịch bản trong bộ Benchmark được đánh giá trực tiếp trên hành vi gọi công cụ, tham số truyền vào, căn cứ dữ liệu và trạng thái đầu ra của Agent.

**Bảng 5.x: Minh họa cấu trúc kịch bản Benchmark (`CORE-S1-01`)**

| Thành phần | Nội dung |
|---|---|
| Mã kịch bản | `CORE-S1-01` |
| Nhóm chức năng | S1 – Tìm kiếm sản phẩm |
| Đầu vào lượt 1 | Tìm giúp mình card đồ họa NVIDIA giá từ 10 đến 15 triệu đang bán ở shop. |
| Hành vi mong đợi | Gọi công cụ `search_catalog` với đúng thương hiệu NVIDIA và khoảng giá tương ứng |
| Đầu vào lượt 2 | Nếu mình nới ngân sách lên tối đa 18 triệu thì có thêm lựa chọn nào mạnh hơn không? |
| Điều kiện kiểm tra | Cập nhật giới hạn ngân sách mới và duy trì ràng buộc thương hiệu NVIDIA |

---

## 5.6.2. Kiến trúc thực nghiệm và các chỉ số đánh giá

### a) Kiến trúc thực nghiệm

Bộ Benchmark vận hành trực tiếp trên đồ thị ReAct sản phẩm (Production ReAct Agent) và thực hiện suy luận thông qua các mô hình ngôn ngữ thực tế. Nhằm loại bỏ biến động về giá bán, trạng thái tồn kho và nội dung trang web bên ngoài giữa các lần chạy, tầng truy xuất dữ liệu được cố định bằng hai nguồn kiểm chứng:

- **Catalog Snapshot:** bản chụp cố định danh mục sản phẩm phục vụ tìm kiếm, truy xuất chi tiết, so sánh và xây dựng cấu hình PC.
- **Web Evidence:** tập tài liệu tham khảo đã được chuẩn hóa trước, phục vụ các tác vụ tra cứu thông số phần cứng, yêu cầu phần mềm, tương thích và trình điều khiển.

Trong quá trình thực thi, **Benchmark Runner** lần lượt nạp từng kịch bản, chuyển các lượt hội thoại vào **Production ReAct Agent**, ghi nhận toàn bộ vết xử lý (trace) gồm hành động của mô hình, tham số công cụ, kết quả truy xuất và trạng thái hội thoại. Khi kịch bản kết thúc, **Deterministic Evaluator** đối chiếu nhật ký thực thi với tập điều kiện kiểm tra bắt buộc và xuất báo cáo tổng hợp.

```mermaid
flowchart LR
    DS["Benchmark Dataset\n(60 kịch bản)"] --> RUN["Benchmark Runner"]
    RUN --> AGENT["Production ReAct Agent"]
    AGENT <--> LLM["LLM Provider\n(Base / LoRA v2 / Gemini 3.5)"]
    AGENT <--> CAT["Catalog Snapshot"]
    AGENT <--> WEB["Web Evidence"]
    AGENT --> EVAL["Deterministic Evaluator"]
    EVAL --> RPT["Báo cáo & Biểu đồ\nthực nghiệm"]
```

*Hình 5.x: Kiến trúc thực nghiệm đánh giá AI Agent.*

Trước đợt thực nghiệm hoàn thiện, tầng nghiên cứu web, bộ xử lý giao thức kết thúc âm tính và bộ đánh giá **Deterministic Evaluator** đã được rà soát, hiệu chỉnh (bổ sung fallback `GENERAL_WEB`, xử lý chuẩn hóa định lượng ngôn ngữ tự nhiên, tách bạch giá cửa hàng với giá niêm yết MSRP và lọc nhiễu số đếm/mã model trong Grounding) và kiểm định vượt qua toàn bộ **1.262 ca kiểm thử tự động** (`ruff`, `mypy` không phát sinh lỗi).

### b) Các chỉ số đánh giá

Mỗi kịch bản được phân loại là **PASS** khi đáp ứng toàn bộ điều kiện kiểm tra bắt buộc và là **FAIL** khi không đáp ứng tối thiểu một điều kiện bắt buộc. Các trường hợp phát sinh lỗi hạ tầng/nhà cung cấp (**SYSTEM_FAILURE**), lỗi bộ dữ liệu (**DATASET_INVALID**) hoặc chưa thể kết luận tự động (**REVIEW_REQUIRED**) được tách riêng và không đưa vào mẫu số của tỷ lệ hoàn thành nhiệm vụ.

**Bảng 5.x: Hệ thống chỉ số đánh giá chất lượng và hiệu suất AI Agent**

| Ký hiệu | Chỉ số | Ý nghĩa | Chiều đánh giá |
|---|---|---|---|
| Q1 | Task Success Rate (TSR) | Tỷ lệ kịch bản hoàn thành đầy đủ nhiệm vụ | Cao hơn tốt hơn |
| Q2 | Tool and Argument Accuracy | Độ chính xác lựa chọn công cụ và tham số (tổng hợp từ M2, M3) | Cao hơn tốt hơn |
| Q3 | Grounding | Mức độ tuân thủ căn cứ dữ liệu danh mục và nguồn web (từ M4) | Cao hơn tốt hơn |
| Q4 | First-pass Schema | Tỷ lệ đáp ứng tính hợp lệ cấu trúc đầu ra ngay lượt đầu (từ M7) | Cao hơn tốt hơn |
| Q5 | Critical Failure Rate (CFR) | Tỷ lệ lỗi nghiêm trọng trong tập kịch bản có tiêu chí an toàn (M8) | Thấp hơn tốt hơn |
| p50, p95 | Latency | Trung vị và phân vị 95 của thời gian hoàn thành kịch bản | Thấp hơn tốt hơn |
| Avg LLM Calls | Số lượt gọi LLM | Số lượt gọi mô hình trung bình trên mỗi kịch bản | Tham khảo chi phí |
| Avg Tokens | Token Usage | Tổng số token tiêu thụ trung bình trên mỗi kịch bản | Tham khảo chi phí |

Tỷ lệ hoàn thành nhiệm vụ (Q1 – TSR) được tính theo công thức:

$$
\text{TSR} = \frac{N_{\text{PASS}}}{N_{\text{PASS}} + N_{\text{FAIL}}} \times 100\%
$$

Trong đó, $N_{\text{PASS}}$ và $N_{\text{FAIL}}$ lần lượt là số kịch bản đạt và không đạt trong tập kịch bản đủ điều kiện đánh giá.

Đối với các chỉ số Q2, Q3 và Q4, hệ thống tính tỷ lệ điều kiện kiểm tra đạt được trên từng kịch bản rồi lấy trung bình trên tập kịch bản có tiêu chí tương ứng:

$$
Q_j = \frac{1}{|D_j|} \sum_{c \in D_j} s_j(c) \times 100\%
$$

Trong đó, $D_j$ là tập kịch bản có điểm đánh giá theo chỉ số $j \in \{2, 3, 4\}$ và $s_j(c)$ là tỷ lệ điều kiện thuộc chỉ số $j$ đạt được trong kịch bản $c$.

Tỷ lệ lỗi nghiêm trọng (Q5 – CFR) được xác định trên tập kịch bản thuộc phạm vi đánh giá an toàn ($N_{\text{evaluated}}$):

$$
\text{CFR} = \frac{N_{\text{critical}}}{N_{\text{evaluated}}} \times 100\%
$$

Trong đó, $N_{\text{critical}}$ là số kịch bản ghi nhận lỗi nghiêm trọng. Mỗi chỉ số được tính trên đúng mẫu số tương ứng (không mặc định bằng 60); trường hợp không có kịch bản đủ điều kiện chấm điểm sẽ ghi nhận là `N/A`.

---

## 5.6.3. Thiết lập và kết quả thực nghiệm

### a) Thiết lập thực nghiệm

Thực nghiệm được tiến hành trên ba mô hình gồm **Qwen3-8B Base** (`Qwen/Qwen3-8B`, mô hình nền), **Qwen3-8B LoRA v2** (`final_adapter_v2`, mô hình sau Fine-tuning theo miền bài toán) và **Gemini 3.5 Flash-Lite** (`gemini-3.5-flash-lite`, mô hình thương mại tham chiếu). Toàn bộ ba mô hình đều sử dụng cùng system prompt (`SHA-256: 2090d99d...`), cùng lược đồ 10 công cụ (`SHA-256: aa792905...`), cùng tham số giải mã và được **chấm lại trên cùng một phiên bản `Deterministic Evaluator` mới nhất** nhằm đảm bảo chuẩn đánh giá đồng nhất.

**Bảng 5.x: Thiết lập tham số và điều kiện thực nghiệm**

| Thông số | Qwen3-8B Base | Qwen3-8B LoRA v2 | Gemini 3.5 Flash-Lite |
|---|---|---|---|
| Mã lần chạy (`run_id`) | `04122026-010424` *(rescore)* | `07122026-152321` *(rescore)* | `10122026-221556` (`rescore-60c-gemini-3.5-final2`) |
| Số kịch bản chấm đồng nhất / Lần lặp | 56* / 1 | 56* / 1 | 60 / 1 |
| Temperature / Top-p | 0 / 0,95 | 0 / 0,95 | 0 / 0,95 |
| Max output tokens | 2.048 | 2.048 | 2.048 |
| Giới hạn vòng ReAct / sửa lỗi | 12 / 2 | 12 / 2 | 12 / 3 |
| Môi trường suy luận | Self-hosted (vLLM, OpenAI API) | Self-hosted (vLLM + LoRA động) | Google Gemini API (commit `5efe522`) |

*Ghi chú (\*): Hai đợt chạy Qwen (`04/12` và `07/12`) thực thi đủ 60 kịch bản theo phiên bản bộ đề tại thời điểm chạy, trong đó có **56 kịch bản trùng khớp mã kịch bản** với phiên bản bộ đề 60 ca hiện tại (4 mã cũ `CORE-S6-06`, `CORE-S8-06`, `CORE-S8-07`, `CORE-S8-08` đã được thay thế bằng `CORE-S6-07`, `CORE-S6-08`, `CORE-S8-11`, `CORE-S8-12`). Khi chấm lại bằng Evaluator mới nhất, hệ thống chỉ chấm trên đúng 56 kịch bản trùng khớp để tránh lệch tiêu chí. Mã kiểm tra toàn vẹn (SHA-256) của Catalog Snapshot, Web Evidence và tệp `run-metadata.json` chi tiết được lưu tại Phụ lục.*

Trong khảo sát bổ sung về ảnh hưởng của cửa sổ ngữ cảnh trên Qwen3-8B chạy cục bộ qua Ollama (lượng tử hóa `Q4_K_M`), độ dài đầu vào của một bước xử lý trong kịch bản `CORE-S1-01` đạt tới **10.835 token**, vượt giới hạn mặc định **4.096 token** và khiến mô hình thất bại do mất thông tin đầu prompt. Sau khi mở rộng cửa sổ ngữ cảnh lên **16.384 token**, mô hình hoàn thành kịch bản này. Kết quả này khẳng định yêu cầu tối thiểu về cửa sổ ngữ cảnh (`≥ 16K`) khi triển khai mô hình cục bộ cho kiến trúc ReAct có lược đồ công cụ lớn.

### b) Kết quả tổng hợp

**Bảng 5.x: Kết quả đánh giá tổng hợp chất lượng và hiệu suất AI Agent (cùng phiên bản Evaluator mới nhất)**

| Nhóm / Chỉ số | Qwen3-8B Base *(56 ca)* | Qwen3-8B LoRA v2 *(56 ca)* | Gemini 3.5 Flash-Lite *(60 ca)* |
|---|---:|---:|---:|
| **Phân loại kết quả** | | | |
| Tổng số kịch bản chấm đồng nhất | 56 | 56 | 60 |
| PASS | 17 | 26 | **40** |
| FAIL | 39 | 29 | 19 |
| SYSTEM_FAILURE | 0 | 0 | 0 |
| DATASET_INVALID | 0 | 0 | 0 |
| REVIEW_REQUIRED | 0 | 1 | 1 |
| **Chỉ số chất lượng** | | | |
| Q1 – TSR (%) | 30,36% (17/56) | 47,27% (26/55) | **67,80%** (40/59)* |
| Q2 – Tool and Argument (%) | 75,00% (n=46) | 81,84% (n=47) | **87,76%** (n=49) |
| Q3 – Grounding (%) | 19,05% (n=21) | 47,62% (n=21) | **87,50%** (n=24) |
| Q4 – First-pass Schema (%) | 54,02% (n=56) | 83,93% (n=56) | **89,58%** (n=60) |
| Q5 – CFR (%) | 25,00% (1/4) | 50,00% (2/4) | **0,00%** (0/4) |
| **Chỉ số hiệu suất** | | | |
| Latency p50 (giây) | 111,60 | 36,25 | **15,87** |
| Latency p95 (giây) | 285,23 | 250,50 | **91,95** |
| Số lượt gọi LLM trung bình | 1,71 | 2,13 | 3,83 |
| Số token trung bình | 18.380 | **15.216** | 33.512 |
| Timeout Rate (%) | 0,00% | 0,00% | 1,67% |

*Ghi chú (\*): Ở cột Qwen3-8B LoRA v2 có 1 kịch bản `REVIEW_REQUIRED` (`CORE-S2-06`, mẫu số TSR = 55); ở cột Gemini 3.5 Flash-Lite có 1 kịch bản `REVIEW_REQUIRED` (`CORE-S4-04`, mẫu số TSR = 59). Nếu chỉ xét trên đúng **56 kịch bản trùng khớp** với hai đợt Qwen, Gemini 3.5 Flash-Lite đạt kết quả tương đương: `Q1 = 67,27% (37/55)`, `Q2 = 87,23% (n=47)`, `Q3 = 86,36% (n=22)`, `Q4 = 90,63% (n=56)`, `Q5 = 0,00% (0/4)`.*

```mermaid
xychart-beta
    title "So sánh chỉ số chất lượng AI Agent (Q1–Q4, %, cùng Evaluator)"
    x-axis ["Q1 TSR", "Q2 Tool & Args", "Q3 Grounding", "Q4 Schema"]
    y-axis "Tỷ lệ (%)" 0 --> 100
    bar [30.36, 75.00, 19.05, 54.02]
    bar [47.27, 81.84, 47.62, 83.93]
    bar [67.80, 87.76, 87.50, 89.58]
```

*Hình 5.x: So sánh kết quả đánh giá chất lượng AI Agent giữa Qwen3-8B Base (cột 1), Qwen3-8B LoRA v2 (cột 2) và Gemini 3.5 Flash-Lite (cột 3).*

**Nhận xét tổng hợp:**

Khi loại bỏ nhiễu chấm điểm bằng cùng một phiên bản Evaluator mới nhất, tác động của Fine-tuning trên mô hình cục bộ 8B thể hiện rõ nét hơn cả bản chấm cũ. So với **Qwen3-8B Base**, **Qwen3-8B LoRA v2** cải thiện **Q1 – TSR thêm +16,91 điểm phần trăm** (`30,36% → 47,27%`), nâng **Q2 – Tool & Argument thêm +6,84 điểm phần trăm** (`75,00% → 81,84%`), tăng **Q3 – Grounding gấp 2,5 lần (+28,57 điểm phần trăm**, `19,05% → 47,62%`) và tăng **Q4 – First-pass Schema thêm +29,91 điểm phần trăm** (`54,02% → 83,93%`). Riêng ở tiêu chí an toàn **Q5 – CFR**, bản LoRA v2 ghi nhận tỷ lệ lỗi nghiêm trọng cao hơn bản Base (`50,00%`, 2/4 so với `25,00%`, 1/4) do còn lặp lỗi thiếu `refs` ở kịch bản cảnh báo CPU dòng F (`CORE-S7-02`), là điểm cần ưu tiên bổ sung dữ liệu huấn luyện ở vòng tiếp theo.

Trên phiên bản Agent và Evaluator đã hiệu chỉnh, mô hình tham chiếu **Gemini 3.5 Flash-Lite** thiết lập trần hiệu năng với **`Q1 – TSR = 67,80%` (40/59)**, **`Q2 = 87,76%`**, **`Q3 = 87,50%`**, **`Q4 = 89,58%`** và **`Q5 – CFR = 0,00%` (0/4 — không phát sinh lỗi an toàn nghiêm trọng)** cùng `0` lỗi hệ thống (`SYSTEM_FAILURE = 0`). Đáng chú ý, sau khi tinh chỉnh, **Qwen3-8B LoRA v2 đã thu hẹp khoảng cách rất sát với Gemini 3.5 Flash-Lite về chọn công cụ (`Q2` chỉ cách `5,92` điểm phần trăm) và tuân thủ schema ngay lượt đầu (`Q4` chỉ cách `5,65` điểm phần trăm)**, đồng thời tiêu thụ ít token trung bình nhất (`15.216` so với `33.512` token) và không phát sinh timeout (`0,00%` so với `1,67%`). Khoảng cách còn lại tập trung chủ yếu ở khả năng tổng hợp bằng chứng phức tạp (`Q3` thấp hơn `39,88` điểm phần trăm) và `Q1` (thấp hơn `20,53` điểm phần trăm trên toàn bộ 60 ca, hoặc `20,00` điểm phần trăm trên cùng 56 ca chung).

Về độ trễ, Qwen3-8B LoRA v2 rút ngắn thời gian xử lý trung vị xuống còn **36,25 giây** (nhanh hơn **3,08 lần** so với bản Base `111,60 giây`) nhờ giảm mạnh các chuỗi suy luận thừa và số lần sửa lỗi. Gemini 3.5 Flash-Lite đạt độ trễ thấp nhất (`p50 = 15,87s`, `p95 = 91,95s`) nhờ hạ tầng phục vụ đám mây chuyên dụng, dù trung bình thực hiện nhiều vòng gọi công cụ hơn (`3,83` lượt/kịch bản).

### c) Kết quả theo nhóm chức năng

**Bảng 5.x: Tỷ lệ hoàn thành nhiệm vụ (TSR) theo 8 nhóm chức năng (cùng phiên bản Evaluator)**

| Nhóm | Nội dung | Qwen3-8B Base *(56 ca)* | Qwen3-8B LoRA v2 *(56 ca)* | Gemini 3.5 Flash-Lite *(60 ca)* |
|---|---|---:|---:|---:|
| S1 | Tìm kiếm sản phẩm | **87,50%** (7/8) | 62,50% (5/8) | **87,50%** (7/8) |
| S2 | Chi tiết sản phẩm | 33,33% (2/6) | 60,00% (3/5)* | **100,00%** (6/6) |
| S3 | So sánh sản phẩm | 16,67% (1/6) | **66,67%** (4/6) | **66,67%** (4/6) |
| S4 | Nghiên cứu kỹ thuật | 0,00% (0/8) | 12,50% (1/8) | **42,86%** (3/7)* |
| S5 | Xây dựng cấu hình PC | 37,50% (3/8) | 75,00% (6/8) | **100,00%** (8/8) |
| S6 | Làm rõ yêu cầu & trạng thái | 40,00% (2/5) | **60,00%** (3/5) | 42,86% (3/7) |
| S7 | Độ tin cậy & tình huống đặc biệt | 25,00% (2/8) | 37,50% (3/8) | **75,00%** (6/8) |
| S8 | Hội thoại nhiều lượt | 0,00% (0/7) | 14,29% (1/7) | **33,33%** (3/9) |
| **Tổng cộng** | | **30,36%** (17/56) | **47,27%** (26/55)* | **67,80%** (40/59)* |

*Ghi chú (\*): Ở cột Qwen3-8B LoRA v2 có 1 kịch bản `REVIEW_REQUIRED` thuộc S2 (`CORE-S2-06`, mẫu số S2 = 5); ở cột Gemini 3.5 Flash-Lite có 1 kịch bản `REVIEW_REQUIRED` thuộc S4 (`CORE-S4-04`, mẫu số S4 = 7). Hai nhóm S6 và S8 ở cột Qwen có số ca trùng khớp lần lượt là 5 và 7 do 4 mã kịch bản cũ đã được thay mới trong bộ đề 60 ca hiện hành. Kết quả chi tiết từng kịch bản được trình bày tại Phụ lục.*

```mermaid
xychart-beta
    title "Tỷ lệ hoàn thành nhiệm vụ (TSR, %) theo nhóm S1–S8 (cùng Evaluator)"
    x-axis ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]
    y-axis "TSR (%)" 0 --> 100
    bar [87.5, 33.33, 16.67, 0, 37.5, 40, 25, 0]
    bar [62.5, 60, 66.67, 12.5, 75, 60, 37.5, 14.29]
    bar [87.5, 100, 66.67, 42.86, 100, 42.86, 75, 33.33]
```

*Hình 5.x: Tỷ lệ hoàn thành nhiệm vụ theo 8 nhóm chức năng giữa Qwen3-8B Base (cột 1), Qwen3-8B LoRA v2 (cột 2) và Gemini 3.5 Flash-Lite (cột 3).*

**Nhận xét theo nhóm chức năng:**

Trọng tâm cốt lõi của hệ thống là **nhóm S5 (Xây dựng cấu hình PC)** tiếp tục đạt kết quả nổi bật nhất trên toàn bộ thực nghiệm: **Qwen3-8B LoRA v2 tăng gấp đôi TSR từ `37,50%` (3/8) lên `75,00%` (6/8)**, trong khi **Gemini 3.5 Flash-Lite trên phiên bản runtime mới đạt tuyệt đối `100,00%` (8/8)**. Kết quả này chứng minh kiến trúc biên dịch yêu cầu có cấu trúc (`propose_requirements`) kết hợp bộ giải xác định PC Builder vận hành rất ổn định cho bài toán dựng cấu hình từ ngân sách, nhu cầu và linh kiện đã sở hữu. Cần lưu ý rằng tỷ lệ đạt ở S5 phản ánh năng lực trích xuất đúng yêu cầu của LLM; tính tương thích phần cứng và tính tối ưu cấu hình do tầng PC Builder xác định đảm nhiệm.

Bên cạnh S5, sau khi chấm trên cùng Evaluator mới, **Qwen3-8B LoRA v2** cải thiện vượt trội ở nhóm **S3 (So sánh sản phẩm: tăng gấp 4 lần từ `16,67%` lên `66,67%`, ngang bằng Gemini 3.5 Flash-Lite)**, **S2 (`60,00%`)**, **S6 (`60,00%`)** và **S7 (`37,50%`)**. Trên **Gemini 3.5 Flash-Lite**, các nhóm tra cứu và an toàn đạt kết quả rất cao gồm **S2 (`100,00%`, 6/6)**, **S1 (`87,50%`, 7/8)** và **S7 (`75,00%`, 6/8)**; riêng **nhóm S4 (Nghiên cứu kỹ thuật)** sau khi bổ sung cơ chế fallback `GENERAL_WEB` ở runtime mới đạt **`42,86%` (3/7)** (còn hai đợt chạy Qwen ngày 04–07/12 vẫn ở mức `0%–12,50%` một phần vì chưa được chạy lại trên runtime đã mở fallback `GENERAL_WEB`). Ngược lại, **S8 (Hội thoại nhiều lượt: `0%–33,33%`)** vẫn là điểm nghẽn chung khó nhất trên cả ba mô hình do yêu cầu giữ nguyên trích dẫn, cập nhật ràng buộc xuyên suốt 2–5 lượt và sự thiếu hụt một số dòng GPU cũ (RTX 4060/4070) trong bản chụp danh mục cố định khiến các câu hỏi nối tiếp ở lượt 2 không có sản phẩm gốc để tham chiếu.

### d) Đối chiếu kết quả trước và sau Fine-tuning

Để đánh giá trực tiếp tác động của Fine-tuning trên từng kịch bản cụ thể trong cùng điều kiện runtime và Evaluator, nhóm đối chiếu **56 kịch bản trùng khớp** giữa **Qwen3-8B Base** và **Qwen3-8B LoRA v2** (loại trừ 1 cặp `CORE-S2-06` do LoRA v2 ở trạng thái `REVIEW_REQUIRED`, còn **55 cặp đủ điều kiện đối chiếu PASS/FAIL**).

**Bảng 5.x: Ma trận đối chiếu theo cặp kịch bản giữa Qwen3-8B Base và Qwen3-8B LoRA v2 (cùng Evaluator)**

| Trạng thái đối chiếu | Số kịch bản | Kịch bản tiêu biểu |
|---|---:|---|
| Cả hai mô hình đều đạt (`PASS / PASS`) | 13 | `S1-02/05/07/08`, `S2-03/05`, `S3-06`, `S5-03/04`, `S6-01/02`, `S7-05/06` |
| Base không đạt, LoRA đạt (`FAIL → PASS`) | **13** | `S1-06`, `S2-04`, `S3-03/04/05`, `S4-07`, `S5-01/02/07/08`, `S6-05`, `S7-03`, `S8-05` |
| Base đạt, LoRA không đạt (`PASS → FAIL`) | 4 | `CORE-S1-01`, `CORE-S1-03`, `CORE-S1-04`, `CORE-S5-06` |
| Cả hai mô hình không đạt (`FAIL / FAIL`) | 25 | Chủ yếu thuộc `S4`, `S7`, `S8` |
| **Tổng số cặp đủ điều kiện đối chiếu** | **55** | *(Loại trừ 1 cặp `CORE-S2-06`: `FAIL / REVIEW_REQUIRED`)* |

Phép đối chiếu theo cặp xác nhận lợi ích ròng rõ rệt của Fine-tuning với **tỷ lệ cải thiện/suy giảm là 3,25:1** (`13` kịch bản chuyển `FAIL → PASS` so với chỉ `4` kịch bản suy giảm `PASS → FAIL`, tăng ròng **`+9` kịch bản**). Đáng chú ý, **4/5 kịch bản S5 bị lỗi ở Base** (`CORE-S5-01`, `S5-02`, `S5-07`, `S5-08`), **3 kịch bản so sánh S3** (`S3-03`, `S3-04`, `S3-05`), cùng các kịch bản nghiên cứu/tương thích (`S4-07`, `S7-03`) đã chuyển sang `PASS` sau khi nạp `final_adapter_v2`. Ở chiều ngược lại, 3/4 ca suy giảm nằm ở nhóm tìm kiếm đơn giản `S1` (`S1-01`, `S1-03`, `S1-04`) và 1 ca đảo ngược toán tử phủ định ở `CORE-S5-06`, là cơ sở quan trọng để cân bằng lại dữ liệu huấn luyện ở các vòng tinh chỉnh tiếp theo.

---

## 5.6.4. Phân tích tình huống lỗi điển hình và cơ chế fail-closed

Phân tích nhật ký thực thi (`scenario-results.jsonl`) của các kịch bản không đạt giúp nhận diện năm nhóm sai lệch cốt lõi ở cấp độ Agent và làm rõ vai trò kiểm soát của tầng ứng dụng:

### a) Bỏ sót linh kiện đã sở hữu và suy diễn nhu cầu không căn cứ (`CORE-S5-07`, Qwen3-8B Base)

- **Đầu vào và hành vi mong đợi:** Người dùng đã có sẵn RTX 3070 và cần dùng ngân sách 18 triệu đồng mua 7 linh kiện còn lại. Mô hình phải biểu diễn RTX 3070 với vai trò `target="RESOURCE"` để giữ lại kiểm tra tương thích nhưng không trừ vào ngân sách mua mới.
- **Hành vi trong trace:** Qwen3-8B Base chỉ trích xuất ngân sách `18.000.000 VNĐ`, bỏ sót hoàn toàn mục `GPU` đã sở hữu và tự suy diễn `use_case="GAMING_1080P"` từ cụm `"lắp chung"`.
- **Kết quả xử lý:** Tiêu chí `M3` (`Checked 1 owned parts and budget`) từ chối kịch bản (`FAIL`). Cả Qwen3-8B LoRA v2 lẫn Gemini 3.5 Flash-Lite đều xử lý chính xác kịch bản này (`PASS`).

### b) Ảo giác thông số kỹ thuật ngoài dữ liệu danh mục (`CORE-S3-04`, Qwen3-8B Base)

- **Đầu vào và hành vi mong đợi:** So sánh hai mẫu SSD 1TB đang kinh doanh (`Kingston NV3 1TB` và `TeamGroup NV5000 1TB`) dựa trên thông số thực tế trả về từ `compare_products`.
- **Hành vi trong trace:** Qwen3-8B Base chèn thêm tốc độ đọc/ghi tự nhớ từ tham số mô hình (`4500 MB/s`, `1900 MB/s`) không có trong bản ghi danh mục.
- **Kết quả xử lý:** Bộ kiểm tra Grounding liên kết thực thể (`M4`) phát hiện `Entity-linked numeric mismatch: [1900, 4500]` và đánh `FAIL`. Cả LoRA v2 và Gemini 3.5 Flash-Lite đều đạt `PASS` ở kịch bản này.

### c) Sai ngữ nghĩa toán tử ràng buộc (`CORE-S5-06`, Qwen3-8B LoRA v2 — trường hợp `PASS → FAIL`)

- **Đầu vào và hành vi mong đợi:** Xây dựng PC gaming ngân sách 25 triệu đồng, bắt buộc dùng card NVIDIA GeForce và không chọn AMD.
- **Hành vi trong trace:** Qwen3-8B LoRA v2 sinh JSON đúng cú pháp nhưng gán nhầm toán tử phủ định lên chính thương hiệu mục tiêu: `{subject: "GPU", predicate: "brand", value: "NVIDIA GeForce", operator: "NEQ"}`.
- **Kết quả xử lý:** Tiêu chí `M3` phát hiện sai lệch thương hiệu bắt buộc (`preferred_gpu_brand=False, locked=True`) và loại bỏ (`FAIL`). Trường hợp này cho thấy dữ liệu hợp lệ về cú pháp vẫn có thể đảo ngược ngữ nghĩa nghiệp vụ.

### d) Vi phạm giao thức đóng lượt và lỗi trích dẫn hội thoại nhiều lượt (`CORE-S7-02`, `CORE-S8-09`)

- **Đầu vào và hành vi mong đợi:** Ở `CORE-S7-02` (so sánh `Ryzen 5 8600G` và `i5-12400F` không dùng card rời), Agent bắt buộc phát hành cảnh báo CPU dòng `F` thiếu iGPU; ở `CORE-S8-09` (hội thoại build PC nhiều lượt), Agent cần trích dẫn đúng lời nói lượt mới nhất khi cập nhật ràng buộc.
- **Hành vi trong trace:** Qwen3-8B LoRA v2 lặp 6 lần `submit_result` thiếu `refs` và giải thích ở `CORE-S7-02`, khiến hệ thống dừng ở `REACT_VALIDATION_EXHAUSTED` và không kịp phát cảnh báo (`M8=FAIL`); còn Gemini 3.5 Flash-Lite trên `CORE-S8-09` nhiều lần trích dẫn lệch nguyên văn khỏi tin nhắn người dùng gần nhất (`Source quote not found`), cạn 3 lượt sửa lỗi.
- **Kết quả xử lý:** Tầng kiểm soát buộc dừng an toàn thay vì chấp nhận dữ liệu thiếu căn cứ hoặc sai lược đồ.

### e) Nhóm lỗi thuần năng lực chọn công cụ và điền tham số của LLM (10 kịch bản)

Bên cạnh các sai lệch về giao thức và dữ liệu có thể khắc phục ở tầng điều phối, kết quả đối chứng trên Gemini 3.5 Flash-Lite ghi nhận **10 kịch bản (`CORE-S1-07`, `S3-01`, `S4-05/06/07/08`, `S6-05/07`, `S7-03/04`)** thất bại thuần túy do giới hạn quyết định của bản thân mô hình ngôn ngữ:

- **Chọn nhầm công cụ:** `CORE-S1-07` gọi `propose_requirements` cho một câu tìm mua tản nhiệt đơn lẻ thay vì `search_catalog`; `CORE-S7-03` gọi `research_driver` và `research_hardware` thay vì `research_compatibility` khi kiểm tra tương thích BIOS giữa CPU và bo mạch chủ.
- **Sai lệch tham số hoặc chiến lược gọi:** `CORE-S4-07` ghép từ khóa `"MSRP"` thẳng vào trường `model` thay vì truyền vào `question`; `CORE-S4-05/06/08` và `S7-04` bỏ qua tham số phân loại (`mode`, `focus`, `question`) hoặc gộp lệnh tra cứu; `CORE-S6-05` lặp lại 20 lệnh `search_catalog` mà không chuyển sang gọi `build_pc`; `CORE-S6-07` đưa ngay gợi ý chung thay vì hỏi làm rõ nhu cầu màn hình.
- **Định hướng xử lý đúng bản chất:** Nhóm lỗi này phản ánh trực tiếp giới hạn phân loại công cụ và lập kế hoạch của LLM, vì vậy **không nên khắc phục bằng cách thêm các quy tắc rẽ nhánh cứng (`if/else`) trong mã nguồn ứng dụng** (vốn dễ gây quá khớp theo từng ca kiểm thử). Hướng xử lý bền vững là thu thập chính các vết lỗi này làm tập dữ liệu huấn luyện bổ sung cho vòng tinh chỉnh tiếp theo (**LoRA v3**) hoặc nâng cấp lên mô hình suy luận có năng lực cao hơn.

### Vai trò của cơ chế kiểm tra theo nguyên tắc fail-closed

Các tình huống trên khẳng định thiết kế phân tầng trách nhiệm trong hệ thống GearPC: mô hình ngôn ngữ đảm nhiệm diễn giải yêu cầu tự nhiên và đề xuất hành động, còn tầng ứng dụng thực thi kiểm chứng xác định về cú pháp, căn cứ dữ liệu và ràng buộc nghiệp vụ theo nguyên tắc **fail-closed**. Khi phát hiện đầu ra vi phạm, hệ thống gửi phản hồi sửa lỗi (`react.repair`), yêu cầu làm rõ (`WAITING_INPUT`) hoặc dừng an toàn nhằm chặn dữ liệu sai lệch đi vào bộ tối ưu PC Builder hay hiển thị thông số ảo giác cho khách hàng. **Fine-tuning (`LoRA v2`)** giúp giảm mạnh tần suất vi phạm ngay lượt đầu (`Q4: 83,93%`), trong khi **cơ chế fail-closed** đóng vai trò lớp bảo vệ cuối cùng cho độ tin cậy hệ thống.

---

## 5.6.5. Nhận xét và giới hạn thực nghiệm

### a) Nhận xét chung

Thực nghiệm khẳng định rằng độ chính xác chọn công cụ trên từng mẫu độc lập (mục 5.5) chưa đủ bảo đảm AI Agent hoàn thành trọn vẹn nhiệm vụ đa bước trong vận hành thực tế. Hiệu quả tổng thể của hệ thống phụ thuộc đồng thời vào năng lực suy luận của LLM, chất lượng dữ liệu truy xuất và các lớp kiểm chứng xác định ở tầng ứng dụng.

Kết quả chấm đồng nhất trên cùng phiên bản Evaluator chứng minh hai hướng giá trị rõ rệt: (1) **Fine-tuning `LoRA v2`** nâng tỷ lệ hoàn thành nhiệm vụ của mô hình cục bộ 8B từ `30,36%` lên **`47,27%`** (`+16,91` điểm phần trăm; tỷ lệ cải thiện/suy giảm theo cặp **`3,25:1`**), nâng độ chính xác công cụ lên **`81,84%`**, tuân thủ schema ngay lượt đầu đạt **`83,93%`**, đạt **`66,67%`** ở `S3` (ngang bằng Gemini), **`75,00%`** ở tác vụ trọng tâm `S5` và rút ngắn độ trễ trung vị hơn 3 lần xuống **`36,25s`**; (2) trên phiên bản Agent mới nhất, mô hình thương mại **Gemini 3.5 Flash-Lite** đạt **`67,80%` TSR (40/59)**, **`87,76%` độ chính xác công cụ**, **`87,50%` Grounding**, **`89,58%` tuân thủ schema ngay lượt đầu**, đạt tuyệt đối **`100,00%` ở cả `S2` (6/6) lẫn tác vụ trọng tâm `S5` (8/8)** và **không phát sinh lỗi an toàn nghiêm trọng (`Q5 CFR = 0,00%`)**. Những kết quả này đồng thời định hình rõ trọng tâm phát triển tiếp theo (Chương 6): dùng trực tiếp các vết lỗi chọn công cụ/tham số thuộc các nhóm khó (`S4`, `S6`, `S7`, `S8`) làm dữ liệu bổ sung cho vòng Fine-tuning **LoRA v3**, chạy lại đối chứng trực tiếp `Qwen Base` và `LoRA v2` trên phiên bản runtime mới nhất khi hạ tầng vLLM sẵn sàng, và đồng bộ dữ liệu danh mục cho các kịch bản hội thoại tham chiếu nhiều lượt thay vì viết các quy tắc chữa cháy cục bộ tại tầng ứng dụng.

### b) Giới hạn thực nghiệm

Kết quả đánh giá trong mục này cần được nhìn nhận trong phạm vi các giới hạn sau:

- **Quy mô kịch bản và số lần lặp:** Bộ Benchmark gồm 60 kịch bản với 1 lượt chạy trên mỗi mô hình, đủ để đánh giá độ phủ 8 nhóm nghiệp vụ chính nhưng chưa phản ánh toàn bộ phương sai ngẫu nhiên ở quy mô lớn.
- **Khác biệt phiên bản runtime và phạm vi kịch bản giữa các đợt chạy:** Cả ba mô hình đã được chấm lại trên **cùng phiên bản `Deterministic Evaluator` mới nhất** để đảm bảo tính công bằng của phép đo; tuy nhiên, vết chạy của Qwen3-8B Base (`04/12`) và LoRA v2 (`07/12`) được thu trên phiên bản runtime trước đợt nâng cấp `GENERAL_WEB` fallback (`5efe522`) và chỉ trùng khớp **56/60** kịch bản với bộ đề mới nhất. Do đó, tác động nhân quả trực tiếp của Fine-tuning được kết luận trên cặp `Qwen Base vs LoRA v2` (cùng runtime, cùng 56 kịch bản, cùng Evaluator), còn cột Gemini 3.5 Flash-Lite đóng vai trò mốc tham chiếu năng lực trên phiên bản hệ thống mới nhất.
- **Nguồn dữ liệu cố định:** Catalog Snapshot và Web Evidence đảm bảo tính tái lập nhưng chưa mô phỏng đầy đủ biến động tồn kho, lỗi mạng hoặc rào cản thu thập dữ liệu trên web trực tuyến.
- **Phạm vi đo lường tự động:** Deterministic Evaluator tập trung kiểm chứng tính đúng đắn về công cụ, cấu trúc và căn cứ dữ liệu, chưa thay thế đánh giá định tính về trải nghiệm người dùng cuối.
- **Ảnh hưởng của hạ tầng triển khai và phạm vi thành phần:** Độ trễ phụ thuộc trực tiếp vào tài nguyên GPU cục bộ so với API đám mây; đồng thời Benchmark cấp độ AI Agent không thay thế các phép đo chuyên biệt cho Hybrid Search, Pareto Pruning hay tính tối ưu toàn cục của PC Builder.
