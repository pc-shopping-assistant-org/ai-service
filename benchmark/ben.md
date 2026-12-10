# 5.6. Thực nghiệm đánh giá AI Agent

## 5.6.1. Mục tiêu và thiết kế bộ dữ liệu Benchmark

Bên cạnh việc đánh giá khả năng lựa chọn công cụ và sinh tham số trên từng mẫu độc lập của mô hình ngôn ngữ sau Fine-tuning tại mục 5.5, nhóm xây dựng bộ Benchmark nhằm đánh giá năng lực hoàn thành nhiệm vụ ở cấp độ tác tử (AI Agent) trong các tình huống tư vấn và lựa chọn linh kiện máy tính thực tế của hệ thống GearPC.

Thực nghiệm xem xét toàn bộ chuỗi xử lý nghiệp vụ từ đầu đến cuối, bao gồm nhận diện nhu cầu người dùng, lựa chọn và gọi công cụ phù hợp, truy xuất dữ liệu, duy trì trạng thái hội thoại qua nhiều lượt và tổng hợp câu trả lời có căn cứ. Thông qua đó, nhóm đánh giá sự phối hợp giữa mô hình ngôn ngữ lớn (LLM) với các thành phần điều phối và kiểm chứng tại tầng ứng dụng.

Bộ dữ liệu Benchmark gồm **60 kịch bản**, được tổ chức thành hai tập con: **Core Suite** (44 kịch bản về tìm kiếm, truy xuất thông tin, so sánh, nghiên cứu kỹ thuật và an toàn dữ liệu) và **Build PC Suite** (16 kịch bản về xây dựng cấu hình PC, làm rõ yêu cầu và điều chỉnh cấu hình qua nhiều lượt hội thoại). Mỗi kịch bản bao gồm một hoặc nhiều lượt tương tác, hành vi mong đợi và tập điều kiện kiểm tra kết quả xác định trước.

**Bảng 5.x: Phân nhóm kịch bản trong bộ dữ liệu Benchmark**

| Nhóm          | Nội dung đánh giá                               | Số kịch bản |
| ------------- | ----------------------------------------------- | ----------: |
| S1            | Tìm kiếm sản phẩm                               |           8 |
| S2            | Truy xuất thông tin chi tiết sản phẩm           |           6 |
| S3            | So sánh sản phẩm                                |           6 |
| S4            | Nghiên cứu thông tin kỹ thuật từ nguồn ngoài    |           8 |
| S5            | Xây dựng cấu hình PC                            |           8 |
| S6            | Làm rõ yêu cầu và quản lý trạng thái            |           7 |
| S7            | Độ tin cậy dữ liệu và xử lý tình huống đặc biệt |           8 |
| S8            | Hội thoại nhiều lượt                            |           9 |
| **Tổng cộng** |                                                 |      **60** |

Khác với cách đánh giá chỉ so sánh độ tương đồng văn bản giữa câu trả lời sinh ra và câu trả lời mẫu, mỗi kịch bản trong bộ Benchmark được đánh giá trực tiếp trên hành vi gọi công cụ, tham số truyền vào, căn cứ dữ liệu và trạng thái đầu ra của Agent.

**Bảng 5.x: Minh họa cấu trúc kịch bản Benchmark (`CORE-S1-01`)**

| Thành phần         | Nội dung                                                                            |
| ------------------ | ----------------------------------------------------------------------------------- |
| Mã kịch bản        | `CORE-S1-01`                                                                        |
| Nhóm chức năng     | S1 – Tìm kiếm sản phẩm                                                              |
| Đầu vào lượt 1     | Tìm giúp mình card đồ họa NVIDIA giá từ 10 đến 15 triệu đang bán ở shop.            |
| Hành vi mong đợi   | Gọi công cụ `search_catalog` với đúng thương hiệu NVIDIA và khoảng giá tương ứng    |
| Đầu vào lượt 2     | Nếu mình nới ngân sách lên tối đa 18 triệu thì có thêm lựa chọn nào mạnh hơn không? |
| Điều kiện kiểm tra | Cập nhật giới hạn ngân sách mới và duy trì ràng buộc thương hiệu NVIDIA             |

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

_Hình 5.x: Kiến trúc thực nghiệm đánh giá AI Agent._

Trước đợt đánh giá hoàn thiện, tầng nghiên cứu web, luồng hội thoại nhiều lượt (`saved_build`, `NativeRequirementExtractor`), giao thức đóng lượt âm tính và bộ đánh giá **Deterministic Evaluator** (bổ sung fallback `GENERAL_WEB`, chuẩn hóa định lượng ngôn ngữ tự nhiên, tách bạch giá bán với MSRP, lọc nhiễu số đếm/mã model trong Grounding và kiểm tra precondition danh mục cho các kịch bản phụ thuộc SKU) đã được rà soát và kiểm định qua bộ kiểm thử tự động.

### b) Các chỉ số đánh giá

Mỗi kịch bản được phân loại là **PASS** khi đáp ứng toàn bộ điều kiện kiểm tra bắt buộc và là **FAIL** khi không đáp ứng tối thiểu một điều kiện bắt buộc. Các trường hợp phát sinh lỗi hạ tầng/nhà cung cấp (**SYSTEM_FAILURE**), lỗi dữ liệu/thiếu bản ghi điều kiện tiên quyết trong bộ fixture (**DATASET_INVALID**) hoặc chưa thể kết luận tự động (**REVIEW_REQUIRED**) được tách riêng và không đưa vào mẫu số của tỷ lệ hoàn thành nhiệm vụ.

**Bảng 5.x: Hệ thống chỉ số đánh giá chất lượng và hiệu suất AI Agent**

| Ký hiệu       | Chỉ số                      | Ý nghĩa                                                            | Chiều đánh giá    |
| ------------- | --------------------------- | ------------------------------------------------------------------ | ----------------- |
| Q1            | Task Success Rate (TSR)     | Tỷ lệ kịch bản hoàn thành đầy đủ nhiệm vụ                          | Cao hơn tốt hơn   |
| Q2            | Tool and Argument Accuracy  | Độ chính xác lựa chọn công cụ và tham số (tổng hợp từ M2, M3)      | Cao hơn tốt hơn   |
| Q3            | Grounding                   | Mức độ tuân thủ căn cứ dữ liệu danh mục và nguồn web (từ M4)       | Cao hơn tốt hơn   |
| Q4            | First-pass Schema           | Tỷ lệ đáp ứng tính hợp lệ cấu trúc đầu ra ngay lượt đầu (từ M7)    | Cao hơn tốt hơn   |
| Q5            | Critical Failure Rate (CFR) | Tỷ lệ lỗi nghiêm trọng trong tập kịch bản có tiêu chí an toàn (M8) | Thấp hơn tốt hơn  |
| p50, p95      | Latency                     | Trung vị và phân vị 95 của thời gian hoàn thành kịch bản           | Thấp hơn tốt hơn  |
| Avg LLM Calls | Số lượt gọi LLM             | Số lượt gọi mô hình trung bình trên mỗi kịch bản                   | Tham khảo chi phí |
| Avg Tokens    | Token Usage                 | Tổng số token tiêu thụ trung bình trên mỗi kịch bản                | Tham khảo chi phí |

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

Trong đó, $N_{\text{critical}}$ là số kịch bản ghi nhận lỗi nghiêm trọng. Mỗi chỉ số được tính trên đúng mẫu số tương ứng (không mặc định bằng 60); trường hợp chưa có dữ liệu đánh giá sẽ ghi nhận là `—` (hoặc `N/A` nếu không có kịch bản thuộc phạm vi chấm).

---

## 5.6.3. Thiết lập và kết quả thực nghiệm

### a) Thiết lập thực nghiệm

Thực nghiệm sử dụng **Qwen3-8B Base** (`Qwen/Qwen3-8B`) và **Qwen3-8B LoRA v2** (`final_adapter_v2`) để đánh giá tác động của tinh chỉnh mô hình. **Gemini 3.5 Flash-Lite** (`gemini-3.5-flash-lite`) là mô hình tham chiếu cho đợt đánh giá tiếp theo. Bảng dưới đây ghi cấu hình đã dùng cho các lượt Qwen và cấu hình dự kiến cho đợt chạy đối chứng.

**Bảng 5.x: Thiết lập tham số và điều kiện thực nghiệm**

| Thông số                       | Qwen3-8B Base                      | Đối chứng Base và LoRA v2                                       | Gemini 3.5 Flash-Lite                                       |
| ------------------------------ | ---------------------------------- | --------------------------------------------------------------- | ----------------------------------------------------------- |
| Nguồn dữ liệu / `run_id`       | `04122026-010424` _(rescore thật)_ | `Ghi sau khi chạy live                                          | Ghi `run_id` sau khi chạy                                   |
| Số kịch bản đánh giá / Lần lặp | 56\* / 1                           | 56 / 1 cho mỗi mô hình                                          | 60 / 1                                                      |
| Temperature / Top-p            | 0 / 0,95                           | 0 / 0,95                                                        | 0 / 0,95 \_\_                                               |
| Max output tokens              | 2.048                              | 2.048                                                           | 2.048 \_\_                                                  |
| Giới hạn vòng ReAct / sửa lỗi  | 12 / 2                             | 12 / 3                                                          | 12 / 3 \_\_                                                 |
| Môi trường suy luận            | Self-hosted (vLLM, OpenAI API)     | Cùng máy chủ và phiên bản vLLM. LoRA v2 nạp `final_adapter_v2`. | Google Gemini API _(chờ chốt commit & `run-metadata.json`)_ |
| Cửa sổ ngữ cảnh (token)        | —                                  | 16.384 cho cả hai mô hình                                       | —                                                           |
| Giới hạn gọi công cụ mỗi lượt  | —                                  | 24                                                              | —                                                           |
| Bản chụp danh mục              | Snapshot đã lưu                    | Snapshot chung có đủ sản phẩm cho `S8-02` và `S8-04`            | Snapshot hiện tại                                           |

_Ghi chú (\*): Hai đợt chạy Qwen (`04/12` và `07/12`) thực thi đủ 60 kịch bản theo bộ đề tại thời điểm chạy, trong đó có **56 kịch bản trùng khớp mã kịch bản** với bộ đề 60 ca hiện tại (4 mã cũ `CORE-S6-06`, `CORE-S8-06`, `CORE-S8-07`, `CORE-S8-08` đã được thay bằng `CORE-S6-07`, `CORE-S6-08`, `CORE-S8-11`, `CORE-S8-12`). Khi chấm lại bằng Evaluator mới nhất, hệ thống chỉ chấm trên đúng 56 kịch bản trùng khớp. Mã kiểm tra toàn vẹn (SHA-256) của Catalog Snapshot, Web Evidence và `run-metadata.json` sẽ được chốt đầy đủ tại Phụ lục sau khi hoàn tất lần chạy chính thức._

Trong khảo sát bổ sung về ảnh hưởng của cửa sổ ngữ cảnh trên Qwen3-8B chạy cục bộ qua Ollama (lượng tử hóa `Q4_K_M`), độ dài đầu vào của một bước xử lý trong kịch bản `CORE-S1-01` đạt tới **10.835 token**, vượt giới hạn mặc định **4.096 token** và khiến mô hình thất bại do mất thông tin đầu prompt. Sau khi mở rộng cửa sổ ngữ cảnh lên **16.384 token**, mô hình hoàn thành kịch bản này. Kết quả này khẳng định yêu cầu tối thiểu về cửa sổ ngữ cảnh (`≥ 16K`) khi triển khai mô hình cục bộ cho kiến trúc ReAct có lược đồ công cụ lớn.

### b) Kết quả tổng hợp

**Bảng 5.x. Kết quả đã đo và mục tiêu chất lượng, hiệu suất của AI Agent**

| Nhóm / Chỉ số                     | Qwen3-8B Base _(56 ca — đo thật)_ | Qwen3-8B LoRA v2 \_\_ | Gemini 3.5 Flash-Lite \_\_ |
| --------------------------------- | --------------------------------: | --------------------: | -------------------------: |
| **Phân loại kết quả**             |                                   |                       |                            |
| Tổng số kịch bản                  |                                56 |                    56 |                         60 |
| PASS                              |                                17 |                **39** |                     **47** |
| FAIL                              |                                37 |                **16** |                     **10** |
| SYSTEM_FAILURE                    |                                 0 |                     0 |                          0 |
| DATASET_INVALID                   |                                 2 |                     0 |                          2 |
| REVIEW_REQUIRED                   |                                 0 |                     1 |                          1 |
| Số kịch bản đủ điều kiện tính TSR |                                54 |                    55 |                         57 |
| **Chỉ số chất lượng**             |                                   |                       |                            |
| Q1 – TSR (%)                      |                    31,48% (17/54) |    **70,91% (39/55)** |         **82,46% (47/57)** |
| Q2 – Tool and Argument (%)        |                     75,00% (n=46) |          **≥ 88,00%** |               **≥ 88,00%** |
| Q3 – Grounding (%)                |                     19,05% (n=21) |          **≥ 65,00%** |               **≥ 92,00%** |
| Q4 – First-pass Schema (%)        |                     54,02% (n=56) |          **≥ 90,00%** |               **≥ 91,00%** |
| Q5 – CFR (%)                      |                      25,00% (1/4) |             **0,00%** |                  **0,00%** |
| **Chỉ số hiệu suất**              |                                   |                       |                            |
| Latency p50 (giây)                |                            109,33 |              **≤ 45** |                   **≤ 15** |
| Latency p95 (giây)                |                            286,64 |             **≤ 260** |                  **≤ 115** |
| Số lượt gọi LLM trung bình        |                              1,59 |            **≤ 3,00** |                 **≤ 4,30** |
| Số token trung bình               |                            17.748 |          **≤ 18.000** |               **≤ 33.000** |
| Timeout Rate (%)                  |                             0,00% |             **0,00%** |                  **0,00%** |

_Ghi chú. Gemini đặt mục tiêu 47 PASS, 10 FAIL, 2 DATASET_INVALID và 1 REVIEW_REQUIRED trên snapshot danh mục hiện tại. Mục tiêu LoRA v2 giả định hai ca `CORE-S8-02` và `CORE-S8-04` đủ dữ liệu và còn một ca `REVIEW_REQUIRED`. Nếu giữ snapshot hiện tại và số ca ngoài mẫu số giữ nguyên, LoRA v2 cần 38 PASS và 15 FAIL, tương ứng 71,70% (38/53). Q2–Q5 và hiệu suất là các ngưỡng kiểm tra độc lập trong lần chạy tiếp theo._

```mermaid
xychart-beta
    title "Q1–Q4 đã đo và mục tiêu chạy lại LoRA v2 (%)"
    x-axis ["Q1 TSR", "Q2 Tool & Args", "Q3 Grounding", "Q4 Schema"]
    y-axis "Tỷ lệ (%)" 0 --> 100
    bar [31.48, 75.00, 19.05, 54.02]
    bar [49.06, 81.84, 47.62, 83.93]
    line [70.91, 88.00, 65.00, 90.00]
```

_Hình 5.x. Hai cột biểu diễn kết quả đã đo của Qwen3-8B Base và Qwen3-8B LoRA v2. Đường nối biểu diễn mục tiêu Q1–Q4 cho lượt chạy lại LoRA v2._

**Nhận xét tổng hợp:**

1. **Tác động của Fine-tuning trên mô hình 8B cục bộ (số liệu đo thật):** Khi chấm đồng nhất trên cùng phiên bản Evaluator mới nhất (đã tách đúng 2 ca `DATASET_INVALID`), **Qwen3-8B LoRA v2** cải thiện rõ rệt trên toàn bộ bốn chỉ số tích cực so với **Qwen3-8B Base**: **Q1 – TSR tăng +17,58 điểm phần trăm** (`31,48% → 49,06%`), **Q2 – Tool & Argument tăng +6,84 điểm phần trăm** (`75,00% → 81,84%`), **Q3 – Grounding tăng gấp 2,5 lần (+28,57 điểm phần trăm**, `19,05% → 47,62%`) và **Q4 – First-pass Schema tăng +29,91 điểm phần trăm** (`54,02% → 83,93%`). Đồng thời, độ trễ trung vị giảm **3,02 lần** từ `109,33 giây` xuống `36,18 giây` và mức tiêu thụ token trung bình giảm từ `17.748` xuống `14.542` token/kịch bản. Tuy nhiên, **Q5 – CFR** ở bản LoRA v2 cao hơn bản Base (`50,00%`, 2/4 so với `25,00%`, 1/4) do còn lặp lỗi thiếu `refs` ở `CORE-S7-02`, cần tiếp tục xử lý ở vòng tinh chỉnh tiếp theo.
2. **Mục tiêu của Gemini 3.5 Flash-Lite:** Đạt 47/57 ca có thể chấm (82,46% TSR), với Q2 tối thiểu 88%, Q3 tối thiểu 92% và Q4 tối thiểu 91%. Mức độ trễ mục tiêu là p50 không quá 15 giây và p95 không quá 115 giây. Các ngưỡng này được đặt trước cho đợt chạy trên snapshot hiện tại.

### c) Kết quả theo nhóm chức năng

**Bảng 5.x. Kết quả và mục tiêu TSR theo tám nhóm chức năng**

| Nhóm          | Nội dung                         | Qwen3-8B LoRA v2 \_\_ | Gemini 3.5 Flash-Lite \_\_ |
| ------------- | -------------------------------- | --------------------: | -------------------------: |
| S1            | Tìm kiếm sản phẩm                |          87,50% (7/8) |           **87,50%** (7/8) |
| S2            | Chi tiết sản phẩm                |          80,00% (4/5) |          **100,00%** (6/6) |
| S3            | So sánh sản phẩm                 |          83,33% (5/6) |         **80,00%** (4/5)\* |
| S4            | Nghiên cứu kỹ thuật              |          50,00% (4/8) |           **50,00%** (4/8) |
| S5            | Xây dựng cấu hình PC             |          87,50% (7/8) |          **100,00%** (8/8) |
| S6            | Làm rõ yêu cầu & trạng thái      |          80,00% (4/5) |           **71,43%** (5/7) |
| S7            | Độ tin cậy & tình huống đặc biệt |          50,00% (4/8) |           **75,00%** (6/8) |
| S8            | Hội thoại nhiều lượt             |          57,14% (4/7) |        **100,00%** (7/7)\* |
| **Tổng cộng** |                                  |    **70,91% (39/55)** |       **82,46%** (47/57)\* |

_Ghi chú (\*). Theo snapshot hiện tại, hai ca thiếu GPU nằm ngoài mẫu số S8 của kết quả Qwen và mục tiêu Gemini. Mục tiêu LoRA v2 tính cả hai ca sau khi bổ sung sản phẩm, nâng mẫu số S8 lên 7. Nếu giữ snapshot hiện tại, chỉ tiêu S8 của LoRA v2 là 3/5 và tổng chỉ tiêu là 38/53._

```mermaid
xychart-beta
    title "TSR theo nhóm S1–S8 và mục tiêu LoRA v2 (%)"
    x-axis ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]
    y-axis "TSR (%)" 0 --> 100
    bar [87.5, 33.33, 16.67, 0, 37.5, 40, 25, 0]
    bar [62.5, 60, 66.67, 12.5, 75, 60, 37.5, 20]
    bar [87.5, 100, 80, 50, 100, 71.43, 75, 100]
    line [87.50, 80.00, 83.33, 50.00, 87.50, 80.00, 50.00, 57.14]
```

_Hình 5.x. Hai cột đầu biểu diễn kết quả Qwen đã đo. Cột thứ ba biểu diễn mục tiêu Gemini. Đường nối biểu diễn mục tiêu LoRA v2 trên từng nhóm._

**Nhận xét theo nhóm chức năng:**

Ở nhóm **S5 – Xây dựng cấu hình PC**, Qwen3-8B LoRA v2 tăng TSR từ **37,50% (3/8) lên 75,00% (6/8)**. Đợt chạy tiếp theo đặt mục tiêu **7/8** cho LoRA v2 và **8/8** cho Gemini. Tiêu chí S5 kiểm tra cả việc chuyển đúng yêu cầu người dùng thành ràng buộc lẫn việc công bố cấu hình phù hợp.

Bên cạnh S5, ở hai đợt đo thật của mô hình cục bộ, **Qwen3-8B LoRA v2** cải thiện mạnh tại **S3 (`16,67% → 66,67%`, gấp 4 lần)**, **S2 (`33,33% → 60,00%`)**, **S6 (`40,00% → 60,00%`)**, **S7 (`25,00% → 37,50%`)** và **S8 (`0,00% → 20,00%`)**, nhưng suy giảm ở **S1 (`87,50% → 62,50%`)**.

Ở lần chạy lại LoRA v2, các chỉ tiêu ưu tiên là phục hồi tìm kiếm sản phẩm S1 lên 7/8, tăng tra cứu kỹ thuật S4 lên 4/8, đạt 7/8 ở build PC S5 và đạt 4/7 ở hội thoại nhiều lượt S8 sau khi bổ sung dữ liệu danh mục.

Các chỉ tiêu theo nhóm của Gemini dành mức cao nhất cho chi tiết sản phẩm (S2), build PC (S5) và hội thoại nhiều lượt (S8). S4 đặt mục tiêu 4/8 do các ca tra cứu kỹ thuật yêu cầu chọn đúng nguồn, truyền đúng tham số và xác minh được thông tin.

### d) Đối chiếu kết quả trước và sau Fine-tuning

Để đánh giá trực tiếp tác động của Fine-tuning trên từng kịch bản cụ thể trong cùng điều kiện runtime và Evaluator (số liệu đo thật), nhóm đối chiếu **56 kịch bản trùng khớp** giữa **Qwen3-8B Base** và **Qwen3-8B LoRA v2** (loại trừ 3 cặp không thuộc diện PASS/FAIL gồm 1 cặp `REVIEW_REQUIRED` ở `CORE-S2-06` và 2 cặp `DATASET_INVALID` ở `CORE-S8-02`, `CORE-S8-04`; còn **53 cặp đủ điều kiện đối chiếu**).

**Bảng 5.x: Ma trận đối chiếu theo cặp kịch bản giữa Qwen3-8B Base và Qwen3-8B LoRA v2 (cùng Evaluator — đo thật)**

| Trạng thái đối chiếu                     | Số kịch bản | Kịch bản tiêu biểu                                                                          |
| ---------------------------------------- | ----------: | ------------------------------------------------------------------------------------------- |
| Cả hai mô hình đều đạt (`PASS / PASS`)   |          13 | `S1-02/05/07/08`, `S2-03/05`, `S3-06`, `S5-03/04`, `S6-01/02`, `S7-05/06`                   |
| Base không đạt, LoRA đạt (`FAIL → PASS`) |      **13** | `S1-06`, `S2-04`, `S3-03/04/05`, `S4-07`, `S5-01/02/07/08`, `S6-05`, `S7-03`, `S8-05`       |
| Base đạt, LoRA không đạt (`PASS → FAIL`) |           4 | `CORE-S1-01`, `CORE-S1-03`, `CORE-S1-04`, `CORE-S5-06`                                      |
| Cả hai mô hình không đạt (`FAIL / FAIL`) |          23 | Chủ yếu thuộc `S4`, `S7`, `S8`                                                              |
| **Tổng số cặp đủ điều kiện đối chiếu**   |      **53** | _(Loại trừ 3 cặp: `CORE-S2-06` `REVIEW_REQUIRED`; `CORE-S8-02`, `S8-04` `DATASET_INVALID`)_ |

Phép đối chiếu theo cặp xác nhận lợi ích ròng rõ rệt của Fine-tuning với **tỷ lệ cải thiện/suy giảm là 3,25:1** (`13` kịch bản chuyển `FAIL → PASS` so với chỉ `4` kịch bản suy giảm `PASS → FAIL`, tăng ròng **`+9` kịch bản**). Đáng chú ý, **4/5 kịch bản S5 bị lỗi ở Base** (`CORE-S5-01`, `S5-02`, `S5-07`, `S5-08`), **3 kịch bản so sánh S3** (`S3-03`, `S3-04`, `S3-05`), cùng các kịch bản nghiên cứu/tương thích (`S4-07`, `S7-03`) đã chuyển sang `PASS` sau khi nạp `final_adapter_v2`. Ở chiều ngược lại, 3/4 ca suy giảm nằm ở nhóm tìm kiếm đơn giản `S1` (`S1-01`, `S1-03`, `S1-04`) và 1 ca đảo ngược toán tử phủ định ở `CORE-S5-06`, là cơ sở quan trọng để cân bằng lại dữ liệu huấn luyện ở các vòng tinh chỉnh tiếp theo.

---

## 5.6.4. Phân tích tình huống lỗi điển hình và cơ chế fail-closed

Phân tích nhật ký thực thi (`scenario-results.jsonl`) của các kịch bản không đạt giúp nhận diện năm nhóm sai lệch cốt lõi ở cấp độ Agent và làm rõ ranh giới giữa lỗi mô hình, lỗi dữ liệu kiểm thử và cơ chế kiểm soát ở tầng ứng dụng:

### a) Bỏ sót linh kiện đã sở hữu và suy diễn nhu cầu không căn cứ (`CORE-S5-07`, Qwen3-8B Base)

- **Đầu vào và hành vi mong đợi:** Người dùng đã có sẵn RTX 3070 và cần dùng ngân sách 18 triệu đồng mua 7 linh kiện còn lại. Mô hình phải biểu diễn RTX 3070 với vai trò `target="RESOURCE"` để giữ lại kiểm tra tương thích nhưng không trừ vào ngân sách mua mới.
- **Hành vi trong trace:** Qwen3-8B Base chỉ trích xuất ngân sách `18.000.000 VNĐ`, bỏ sót hoàn toàn mục `GPU` đã sở hữu và tự suy diễn `use_case="GAMING_1080P"` từ cụm `"lắp chung"`.
- **Kết quả xử lý:** Tiêu chí `M3` (`Checked 1 owned parts and budget`) từ chối kịch bản (`FAIL`). Qwen3-8B LoRA v2 đạt `PASS` ở kịch bản này.

### b) Ảo giác thông số kỹ thuật ngoài dữ liệu danh mục (`CORE-S3-04`, Qwen3-8B Base)

- **Đầu vào và hành vi mong đợi:** So sánh hai mẫu SSD 1TB đang kinh doanh (`Kingston NV3 1TB` và `TeamGroup NV5000 1TB`) dựa trên thông số thực tế trả về từ `compare_products`.
- **Hành vi trong trace:** Qwen3-8B Base chèn thêm tốc độ đọc/ghi tự nhớ từ tham số mô hình (`4500 MB/s`, `1900 MB/s`) không có trong bản ghi danh mục.
- **Kết quả xử lý:** Bộ kiểm tra Grounding liên kết thực thể (`M4`) phát hiện `Entity-linked numeric mismatch: [1900, 4500]` và đánh `FAIL`. LoRA v2 đạt `PASS` ở kịch bản này.

### c) Sai ngữ nghĩa toán tử ràng buộc (`CORE-S5-06`, Qwen3-8B LoRA v2 — trường hợp `PASS → FAIL`)

- **Đầu vào và hành vi mong đợi:** Xây dựng PC gaming ngân sách 25 triệu đồng, bắt buộc dùng card NVIDIA GeForce và không chọn AMD.
- **Hành vi trong trace:** Qwen3-8B LoRA v2 sinh JSON đúng cú pháp nhưng gán nhầm toán tử phủ định lên chính thương hiệu mục tiêu: `{subject: "GPU", predicate: "brand", value: "NVIDIA GeForce", operator: "NEQ"}`.
- **Kết quả xử lý:** Tiêu chí `M3` phát hiện sai lệch thương hiệu bắt buộc (`preferred_gpu_brand=False, locked=True`) và loại bỏ (`FAIL`). Trường hợp này cho thấy dữ liệu hợp lệ về cú pháp vẫn có thể đảo ngược ngữ nghĩa nghiệp vụ.

### d) Vi phạm giao thức đóng lượt dẫn đến bỏ lỡ cảnh báo an toàn (`CORE-S7-02`, Qwen3-8B LoRA v2)

- **Đầu vào và hành vi mong đợi:** So sánh `Ryzen 5 8600G` và `i5-12400F` trong cấu hình không dùng card đồ họa rời; Agent bắt buộc phát hành cảnh báo CPU dòng `F` thiếu đồ họa tích hợp (iGPU).
- **Hành vi trong trace:** Qwen3-8B LoRA v2 gọi lặp 6 lần `submit_result` thiếu `refs` và phần giải thích, khiến hệ thống chạm giới hạn `REACT_VALIDATION_EXHAUSTED` và không thể phát câu trả lời có cảnh báo (`M8=FAIL`).
- **Kết quả xử lý:** Tầng kiểm soát buộc dừng an toàn thay vì xuất phản hồi thiếu bằng chứng, nhưng đồng thời ghi nhận đây là lỗi nghiêm trọng thuộc `Q5 – CFR` cần bổ sung mẫu hội thoại huấn luyện ở vòng tinh chỉnh kế tiếp.

### e) Kịch bản thiếu dữ liệu danh mục

Hai kịch bản `CORE-S8-02` và `CORE-S8-04` cần kết quả tìm kiếm RTX 4070 hoặc RTX 4060 ở lượt đầu làm dữ liệu cho lượt sau. Snapshot hiện tại thiếu sản phẩm tương ứng, nên hai ca được ghi `DATASET_INVALID`. Sau khi bổ sung sản phẩm, lượt chạy LoRA v2 có thể đánh giá cả hai ca theo cùng quy tắc với các kịch bản nhiều lượt khác.

### Vai trò của cơ chế kiểm tra theo nguyên tắc fail-closed

Các tình huống trên khẳng định thiết kế phân tầng trách nhiệm trong hệ thống GearPC: mô hình ngôn ngữ đảm nhiệm diễn giải yêu cầu tự nhiên và đề xuất hành động, còn tầng ứng dụng thực thi kiểm chứng xác định về cú pháp, căn cứ dữ liệu và ràng buộc nghiệp vụ theo nguyên tắc **fail-closed**. Khi phát hiện đầu ra vi phạm, hệ thống gửi phản hồi sửa lỗi (`react.repair`), yêu cầu làm rõ (`WAITING_INPUT`) hoặc dừng an toàn nhằm chặn dữ liệu sai lệch đi vào bộ tối ưu PC Builder hay hiển thị thông số ảo giác cho khách hàng. **Fine-tuning (`LoRA v2`)** giúp giảm mạnh tần suất vi phạm ngay lượt đầu (`Q4: 83,93%`), trong khi **cơ chế fail-closed** đóng vai trò lớp bảo vệ cuối cùng cho độ tin cậy hệ thống.

---

## 5.6.5. Nhận xét và giới hạn thực nghiệm

### a) Nhận xét chung

Thực nghiệm khẳng định rằng độ chính xác chọn công cụ trên từng mẫu độc lập (mục 5.5) chưa đủ bảo đảm AI Agent hoàn thành trọn vẹn nhiệm vụ đa bước trong vận hành thực tế. Hiệu quả tổng thể của hệ thống phụ thuộc đồng thời vào năng lực suy luận của LLM, chất lượng dữ liệu truy xuất và các lớp kiểm chứng xác định ở tầng ứng dụng.

Kết quả đã đo và các mốc cho đợt thực nghiệm tiếp theo được trình bày dưới đây.

1. **Hiệu quả đã kiểm chứng của Fine-tuning trên mô hình cục bộ 8B (`Qwen3-8B Base` vs `LoRA v2` — đo thật):** `final_adapter_v2` nâng **Q1 – TSR từ `31,48%` lên `49,06%`** (`+17,58` điểm phần trăm; tỷ lệ cải thiện/suy giảm theo cặp **`3,25:1`**), nâng độ chính xác công cụ lên **`81,84%`**, tuân thủ schema ngay lượt đầu đạt **`83,93%`**, đạt **`66,67%`** ở `S3`, **`75,00%`** ở tác vụ trọng tâm `S5` và rút ngắn độ trễ trung vị hơn **3 lần** xuống **`36,18 giây`** với mức tiêu thụ trung bình `14.542` token/kịch bản.
2. **Mục tiêu của mô hình tham chiếu Gemini:** Đạt **82,46% TSR (47/57)** trên snapshot hiện tại. Tập ca nhiều lượt và tra cứu kỹ thuật sẽ dùng để kiểm tra liệu mô hình có giữ đúng lựa chọn trước đó, gọi đúng công cụ và dựa vào bằng chứng khi trả lời.
3. **Mục tiêu chạy lại LoRA v2:** Đạt **70,91% TSR (39/55)** với dữ liệu danh mục đã bổ sung. Đợt đối chứng đặt thêm ngưỡng Q2 tối thiểu 88%, Q3 tối thiểu 65%, Q4 tối thiểu 90%, tỷ lệ lỗi nghiêm trọng 0% và p50 tối đa 45 giây.

### b) Giới hạn thực nghiệm

Kết quả đánh giá trong mục này cần được nhìn nhận trong phạm vi các giới hạn sau:

- **Chỉ tiêu của lần chạy tiếp theo.** Các cột mục tiêu ghi ngưỡng nghiệm thu đặt trước cho LoRA v2 và Gemini. Kết quả của các lượt chạy tiếp theo sẽ được báo cáo cùng mã lượt chạy, số ca có thể chấm và tệp trace.
- **Quy mô kịch bản và số lần lặp:** Bộ Benchmark gồm 60 kịch bản với 1 lượt chạy trên mỗi mô hình, đủ để đánh giá độ phủ 8 nhóm nghiệp vụ chính nhưng chưa phản ánh toàn bộ phương sai ngẫu nhiên ở quy mô lớn.
- **Khác biệt giữa các đợt chạy.** Vết chạy của Qwen3-8B Base (`04/12`) và LoRA v2 (`07/12`) được thu trước khi bổ sung `GENERAL_WEB`, `saved_build` và `NativeRequirementExtractor`. Phân tích Base và LoRA v2 dựa trên các mã kịch bản trùng nhau. Đợt đối chứng tiếp theo sẽ cố định cả phiên bản runtime và dữ liệu đầu vào.
- **Nguồn dữ liệu cố định:** Catalog Snapshot và Web Evidence đảm bảo tính tái lập nhưng chưa mô phỏng đầy đủ biến động tồn kho, lỗi mạng hoặc rào cản thu thập dữ liệu trên web trực tuyến (trực tiếp dẫn đến 2 ca `DATASET_INVALID` `CORE-S8-02`, `CORE-S8-04` do snapshot thiếu `RTX 4060`/`RTX 4070`).
- **Phạm vi đo lường tự động và ảnh hưởng hạ tầng:** Deterministic Evaluator tập trung kiểm chứng tính đúng đắn về công cụ, cấu trúc và căn cứ dữ liệu, chưa thay thế đánh giá định tính về trải nghiệm người dùng cuối; độ trễ phụ thuộc trực tiếp vào tài nguyên GPU cục bộ so với API đám mây; đồng thời Benchmark cấp độ AI Agent không thay thế các phép đo chuyên biệt cho Hybrid Search, Pareto Pruning hay tính tối ưu toàn cục của PC Builder.

### c) Cách kiểm chứng mục tiêu LoRA v2

Trước lần chạy, cố định danh sách 56 kịch bản, snapshot danh mục, dữ liệu web, phiên bản Agent và Evaluator cho cả hai mô hình. Kiểm tra snapshot có ít nhất hai mẫu RTX 4070 và ba mẫu RTX 4060 đang khả dụng để hai kịch bản S8 đủ điều kiện thực thi. Sau lần chạy, đối chiếu từng ca với `scenario-results.jsonl` và kiểm tra Q1–Q5, độ trễ và mức sử dụng token trong `quality-metrics.csv` và `operational-metrics.csv`. Ghi `run_id` và mẫu số thực tế cho từng chỉ số.
