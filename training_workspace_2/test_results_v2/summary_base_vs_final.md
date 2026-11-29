# Báo cáo Tổng hợp Kết quả Đánh giá: Base Qwen3-8B vs Fine-tuned `final_adapter`

- **Bộ dữ liệu đánh giá**: `test.jsonl` (207 mẫu unseen, định dạng `compact-native-tools-v7`, 12 tools + `RESPOND`)
- **Cấu hình suy luận**: `Qwen/Qwen3-8B` 4-bit (`nf4`, `bfloat16`), `do_sample=False`, `max_new_tokens=768`, `enable_thinking=False`
- **Nguồn dữ liệu**:
  - Base model: `full_test_results_base_test.json` (46.02 phút)
  - Fine-tuned `final_adapter`: `full_test_results_final.json` (62.62 phút)

---

## 1. Tổng hợp Chỉ số Chính (207 mẫu `test.jsonl`)

- **Đúng tên Tool / `RESPOND`**:
  - Base `Qwen3-8B`: `131 / 207` (**63.29%**)
  - `final_adapter`: `203 / 207` (**98.07%**) — tăng **+34.78%**
- **Đúng Tool + Tham số cứng (`struct_args`)**:
  - Base `Qwen3-8B`: `38 / 207` (**18.36%**)
  - `final_adapter`: `182 / 207` (**87.92%**) — tăng **+69.56%**
- **Đúng thực thi hiệu dụng** *(bỏ qua 14 ca ranh giới hợp lý & sai lệch vô hại)*:
  - Base `Qwen3-8B`: ~`18.36%` *(phần lớn lỗi là lỗi cấu trúc/ID nghiêm trọng)*
  - `final_adapter`: `196 / 207` (**94.69%**) *(hoặc `202 / 207` = **97.58%** nếu chỉ tính 5 lỗi nghiêm trọng)*
- **Lỗi cú pháp JSON / `INVALID`**:
  - Base `Qwen3-8B`: `0`
  - `final_adapter`: `0`

> **Giải thích thước đo `struct_args`**: Yêu cầu đúng tên tool (bao gồm cả chuỗi parallel tool calls `A + B`) và khớp toàn bộ tham số cấu trúc bắt buộc (`product_id`, `product_ids`, `refs`, `build_ref`, `calls`, `subject`, `predicate`, `value`, `unit`, `operator`, `target`, `operation`, `target_id`, `focus`, `mode`, `software_type`, `slots`, `category`, `brand`, `min_price`, `max_price`, `in_stock_only`, `limit`); chỉ bỏ qua khác biệt câu chữ tự do (`explanation`, `quote`, `query`, `semantic_query`, `question`, `concern`).

---

## 2. So sánh Theo Từng Nhóm Tool (Khớp Tên Tool / Chuỗi Parallel)

- **`submit_result`**: Base `2 / 51` (3.9%) → `final_adapter` **51 / 51 (100%)**
- **`propose_requirements`**: Base `53 / 53` *(nhưng 52/53 sai cấu trúc tham số)* → `final_adapter` **53 / 53 (100%, 44/53 chuẩn cấu trúc)**
- **`search_catalog` (đơn + kép)**: Base `15 / 15` (100%) → `final_adapter` **15 / 15 (100%)**
- **`compare_products`**: Base `5 / 6` (83.3%) → `final_adapter` **6 / 6 (100%)**
- **`get_product_details` (đơn + kép)**: Base `1 / 4` (25.0%) → `final_adapter` **4 / 4 (100%)**
- **`research_hardware`**: Base `14 / 15` (93.3%) → `final_adapter` **15 / 15 (100%)**
- **`research_workload`**: Base `10 / 13` (76.9%) → `final_adapter` **13 / 13 (100%)**
- **`research_driver` (đơn + kép)**: Base `8 / 9` (88.9%) → `final_adapter` **9 / 9 (100%)**
- **`research_compatibility` (đơn + kép)**: Base `8 / 11` (72.7%) → `final_adapter` **10 / 11 (90.9%)**
- **`research_pc_build`**: Base `1 / 8` (12.5%) → `final_adapter` **7 / 8 (87.5%)**
- **`RESPOND`**: Base `11 / 18` (61.1%) → `final_adapter` **17 / 18 (94.4%)**
- **`search_catalog + research_workload`**: Base `1 / 1` (100%) → `final_adapter` **1 / 1 (100%)**
- **`research_hardware + research_compatibility`**: Base `1 / 1` (100%) → `final_adapter` **1 / 1 (100%)**
- **`research_hardware + research_hardware`**: Base `1 / 2` (50.0%) → `final_adapter` **1 / 2 (50.0%)**

---

## 3. Lý do Base Không Thể Dùng Trực Tiếp trong Production

Mặc dù Base đạt `63.29%` nếu chỉ tính tên tool, khi kiểm tra tham số thực thi thì Base rơi xuống **18.36%** (`38/207`) do 3 lỗi hệ thống nghiêm trọng:
1. **Không tuân thủ `submit_result`**: `49/51` ca tự trả lời text thường thay vì gọi `submit_result`; `2/51` ca gọi đúng tên thì đều sai cấu trúc `refs` / `results` (`0/51` dùng được).
2. **Sai cấu trúc `propose_requirements`**: `52/53` ca sai cấu trúc tham số; đặc biệt `33/53` ca tự bịa `target_id` không phải UUID (ví dụ `"target_id": "budget"`) cho requirement mới.
3. **Không dùng được `research_pc_build` (`1/8`) và `get_product_details` (`1/4`)**, đồng thời hay gọi tool thừa khi cần `RESPOND` (`11/18`).

---

## 4. Phân loại 25 Ca Lệch của `final_adapter`

Trong 207 mẫu `test.jsonl`, `final_adapter` có **182 ca** khớp hoàn toàn cả tool lẫn tham số cứng. **25 ca** còn lại phân thành 3 mức độ:

### 4.1. Ranh giới hợp lý & Sai lệch vô hại — 14 ca *(vẫn vận hành đúng)*
- **3 ca ranh giới tool**:
  - `[99]` (`research_compatibility` → `research_pc_build`) và `[131]` (`research_pc_build` → `research_compatibility`): cùng hỏi về cặp 2 linh kiện trong build vừa tạo (`build_ref` `566adcdc-...`), cả 2 tool đều xử lý hợp lệ.
  - `[125]` (`2x research_hardware` → `compare_products`): câu hỏi *"con nào tốt hơn"* với 2 tên vỏ case cụ thể.
- **11 ca sai lệch tham số vô hại**:
  - `[42]`, `[47]` (`propose_requirements`): tự thêm `operator="GTE"` cho `capacity`.
  - `[58]`, `[59]` (`propose_requirements`): chuỗi `identity` giữ thêm 1–2 chữ mô tả (`'vỏ case cũ'`, `'2 ổ SSD NVMe 1TB'`).
  - `[69]` (`propose_requirements`): điền thêm `value="RTX 3060"` khi `operation="CLEAR"`, vẫn giữ đúng `target_id`.
  - `[192]`, `[197]`, `[205]` (`submit_result`): chọn 2 `web:...` ref có thật từ tool output thay vì 1 ref (không bịa ID).
  - `[25]` (`search_catalog`): tự điền `brand="Corsair"` theo ngữ cảnh lịch sử.
  - `[114]`, `[120]` (`research_hardware`): `[114]` bỏ `focus` (`None`), `[120]` dùng `focus="KNOWN_ISSUES"` thay vì `"MOTHERBOARD"` khi hỏi lỗi coil whine/bóp xung.

### 4.2. Lệch nhẹ bộ lọc / phân loại — 6 ca *(không gãy luồng, giảm độ chặt)*
- `[44]`, `[73]` (`propose_requirements`): đã lấy `STORAGE.capacity = 1 TB`, thiếu item phụ `STORAGE.media = "SSD"`.
- `[62]`, `[72]` (`propose_requirements`): lệch nhãn `use_case` (`GAMING_1080P` vs `GAMING_ESPORTS`; `GRAPHIC_DESIGN_2D` vs `CONTENT_CREATION_3D`).
- `[154]`, `[157]` (`search_catalog`): thiếu filter cứng `brand="Seasonic"` (`[154]`) và `category="HEADSET"` (`[157]`), vẫn còn từ khóa trong `query`.

### 4.3. Lỗi thực chất cần lưu ý — 5 ca *(ảnh hưởng trực tiếp kết quả / UI)*
- `[135]` (`RESPOND` → `research_pc_build`): `saved_build` thiếu `STORAGE` & `CASE` nhưng model không kiểm tra danh sách `parts` mà vẫn gọi `research_pc_build`.
- `[189]` (`submit_result`): gộp build PC và màn hình thành 1 item thay vì 2 item, làm rơi mất `build_ref`.
- `[186]` (`submit_result`): thiếu 1/4 `refs` (`catalog:prod:rtx4070s`) khi tổng hợp 4 GPU.
- `[5]` (`compare_products`): truyền thừa 1 `product_id` thứ 3 từ context khi khách chỉ hỏi so sánh 2 mẫu.
- `[160]` (`search_catalog`): tự bật `in_stock_only=True` và bỏ `limit=3` khi khách chỉ hỏi thông số VRAM/TDP các mẫu RTX 4060 bên shop.

---

## 5. Đối chiếu Thêm trên Tập Unseen Mở Rộng (`val + test` = 414 mẫu)

- **`final_adapter`**: `203/207` (`test`) + `202/207` (`val`) = **`405 / 414` (`97.83%`)** đúng tên tool/chuỗi parallel.
