# Benchmark đối chứng Pareto Pruning cho PC Builder (ISSUE-207)

Báo cáo này được sinh tự động bởi `benchmark/pc_pareto/report.py` từ dữ liệu thô trong `results/`; mọi con số đều tính từ dữ liệu đó. Không dùng LLM, mạng hay cơ sở dữ liệu production.

## 0. Tóm tắt

- Trên **2588 ca** vét cạn được (**5865** phép so sánh ca × mục tiêu): Pareto ON sau khi sửa tìm đúng tối ưu **5865/5865**, Pareto OFF **5865/5865**, 0 cấu hình vi phạm ràng buộc ở cả hai.
- Lỗi gốc (CPU–GPU) tái hiện được: bản trước khi sửa mất nghiệm tối ưu ở **42** ca, tối đa lệch **5.81%** điểm (C0: 5790/5865).
- Giảm không gian: cắt nhánh theo ràng buộc giảm 97.82% so với lý thuyết; Pareto giảm thêm **24.37%** số tổ hợp đánh giá (tổng thời gian B/C = 1.26×). Đóng góp chính vẫn là cắt nhánh, không phải Pareto.
- Catalog thật: Pareto loại 25–45% số ứng viên trong pool nhưng **không** làm tìm kiếm vét cạn (median B/C = 0.97×; khi chạm giới hạn đánh giá, Pareto ON còn chậm hơn do chi phí tính dominance). Kết quả ở đây không phải chứng minh tối ưu.
- Phân tích độ nhạy: trên catalog thật phạt CPU–GPU không kích hoạt nên không phân biệt được tham số; chỉ có mô tả độ ổn định, không kết luận tham số tốt nhất.

## 1. Môi trường

- Python 3.12.13 · Linux-7.3.4-300.fc45.x86_64-x86_64-with-glibc2.44
- CPU: AMD Ryzen 7 7840HS with Radeon 780M Graphics (16 luồng logic), chạy tuần tự một tiến trình
- Commit ai-service: `2c4a56611a` (cây làm việc có sửa đổi khi đo: True)
- `max_evaluations` mặc định của optimizer: 250,000; dung sai coi là cùng điểm: 1e-06
- Đo thời gian: 1 lần khởi động (warmup) + 3 lần đo mỗi ca/phương pháp, lấy median của ca; median/p95 tính trên các ca. C0 chỉ chạy 1 lần (chỉ dùng để đếm lỗi, không đo thời gian).

## 2. Công thức và điều kiện thống trị


**Điểm xây dựng** (`score_build`): tổng có trọng số của các chiều đã chuẩn hóa 0–100
(`gpu_perf`, `cpu_perf`, `gpu_vram = vram/24`, `ram_capacity = GB/ram_saturation`, `platform_longevity`,
`psu_quality`, `psu_headroom`, `cost_efficiency = (gpu+cpu)/√(chi tiêu, triệu)/50`...), sau đó:

```
gap      = | gpu_perf − cpu_perf |                       (điểm đã kẹp 0–100)
penalty  = min(max_penalty, (gap − threshold) · slope)   nếu gap > threshold, ngược lại 0
score    = max(0, Σ wᵢ·dimᵢ − penalty)  → cộng thưởng CUDA / đa nhân / iGPU, mỗi bước kẹp ≤ 100
```

Với GAMING_1440P: threshold = 25, slope = 0.4, max_penalty = 12.

**Điều kiện thống trị Pareto** (`dominates(better, worse)`), cho cùng một hạng mục:

1. `better.price ≤ worse.price` (bảo toàn ngân sách).
2. Cùng giao diện tương thích: socket, loại RAM, dạng mainboard, GPU rời/iGPU; thêm cho từng hạng mục:
   RAM cùng `dimm_type`, cùng RDIMM/ECC, `kit_modules` đã biết và không lớn hơn; CPU giữ iGPU, stock cooler
   và hỗ trợ RDIMM/ECC; cooler giữ loại AIO/radiator, TDP định mức (cooler không ghi TDP chỉ bị thống trị bởi cooler cũng không ghi TDP),
   socket hỗ trợ; case hỗ trợ tập form factor ⊇ và radiator ≥; SSD M.2 không thay cho non-M.2.
3. Mọi chiều liên quan đến điểm số/tương thích không kém hơn (TDP, chiều dài, chiều cao thấp hơn là tốt; điểm, VRAM, dung lượng, công suất cao hơn là tốt).
4. Ít nhất một chiều (giá hoặc chỉ số) tốt hơn nghiêm ngặt. Thiếu dữ liệu ở bất kỳ chiều nào ⇒ **không** loại.
5. **(mới) Cân bằng CPU–GPU** — khi profile có `bottleneck_threshold`, tăng `performance_score` của GPU/CPU chỉ được coi là cải thiện nếu chứng minh được
   `w·(Δperf) ≥ penalty(better, p) − penalty(worse, p)` với mọi đối tác `p` (điểm CPU cho GPU, điểm GPU cho CPU, và iGPU riêng của CPU đó),
   trong đó `w` là trọng số `gpu_perf`/`cpu_perf` của mục tiêu đang xét. Vì phạt là hàm Lipschitz theo `gap` với hệ số `slope`, `w ≥ slope`
   đủ cho mọi đối tác; nếu không thì kiểm tra từng đối tác trong pool; không biết đối tác ⇒ giữ ứng viên. Các số hạng còn lại của điểm
   (cost-efficiency, headroom, thưởng) đều không giảm khi thay bằng `better`, và `max(0,·)`, `min(100,·)` đơn điệu, nên điều kiện trên là đủ.

Optimizer chỉ loại ứng viên khi nó bị thống trị ở **cả ba** mục tiêu (PERFORMANCE, BALANCED, UPGRADE_FRIENDLY).

## 3. Phương pháp

- **A — Brute Force**: `oracle.py`, duyệt *toàn bộ* tích Descartes 8 hạng mục (cộng iGPU/stock cooler của từng CPU), không loại ứng viên, không cắt nhánh, không giới hạn số tổ hợp. Chỉ dùng chung với optimizer: `check_compatibility_status`, `calculate_power_estimate`, `score_build`/`apply_soft_preferences` (luật nghiệp vụ và hàm chấm điểm). Không dùng code liệt kê/cắt nhánh/pool/loại bỏ của optimizer.
- **B**: `DeterministicPCOptimizer(enable_pruning=False)` (cắt nhánh theo giá/tương thích + rút gọn đại số CASE/COOLER).
- **C**: `DeterministicPCOptimizer(enable_pruning=True)` sau khi sửa.
- **C0**: như C nhưng vô hiệu hóa riêng bước chứng minh cân bằng CPU–GPU (mô phỏng lỗi gốc) — chỉ để đếm mức độ ảnh hưởng của lỗi.
- Một phương pháp "tìm đúng tối ưu" cho (ca, mục tiêu) khi điểm của nó bằng điểm tối ưu của Brute Force trong dung sai 1e-6 (nghiệm tương đương khi hòa điểm đều được chấp nhận). Gap = (tối ưu − điểm phương pháp)/tối ưu. Mỗi build trả về được kiểm lại độc lập về ngân sách, tương thích, linh kiện đã có/ghim/khóa hãng.
- Dữ liệu: catalog tổng hợp có seed cố định (giá tương quan hiệu năng + nhiễu để có linh kiện bị thống trị), các chế độ edge (socket, RAM, PSU, kích thước), họ phản ví dụ phạt CPU–GPU, ràng buộc người dùng (khóa hãng, ghim, linh kiện đã có, khóa form factor, ưu tiên mềm, profile phụ), và các mẫu con của catalog thật.

## 4. Kết quả đối chứng trên catalog nhỏ (vét cạn được)

Số ca: **2588** (catalog × profile × ngân sách × ràng buộc); **2069** ca có ít nhất một cấu hình hợp lệ, **5865** phép so sánh (ca × mục tiêu) mà Brute Force tìm được nghiệm. Các ca còn lại Brute Force xác nhận *không có cấu hình hợp lệ* và cả B lẫn C cũng trả về không có build (khớp).

### Bảng chính: độ chính xác (so với Brute Force)

| Phương pháp | Phép so sánh | Tìm đúng tối ưu | Tỷ lệ | Optimality gap TB | Gap lớn nhất | Cấu hình vi phạm | Ca sai ≥1 mục tiêu |
|---|---:|---:|---:|---:|---:|---:|---:|
| A — Brute Force (ground truth) | 5865 | 5865 | 100.00% | 0.0000% | 0.0000% | 0 | 0 |
| B — tìm kiếm ràng buộc, Pareto OFF | 5865 | 5865 | 100.00% | 0.0000% | 0.0000% | 0 | 0 |
| C — tìm kiếm ràng buộc, Pareto ON (đã sửa) | 5865 | 5865 | 100.00% | 0.0000% | 0.0000% | 0 | 0 |
| C0 — Pareto ON trước khi sửa (tắt chứng minh CPU–GPU) | 5865 | 5790 | 98.72% | 0.0165% | 5.8140% | 0 | 42 |

### Không gian tìm kiếm và thời gian (toàn bộ ca)

| Phương pháp | Tổ hợp lý thuyết | Tổ hợp đánh giá đầy đủ | Ứng viên bị loại | Giảm so với lý thuyết | Median / ca (ms) | p95 / ca (ms) | Tổng thời gian (s) | Enumeration chưa hoàn tất |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A — Brute Force | 18,173,063 | 23,027,347 | 0 | 0% (không cắt) | 38.37 | 191.09 | 160.8 | 0 |
| B — tìm kiếm ràng buộc, Pareto OFF | 18,173,063 | 395,494 | 0 | 97.82% | 3.27 | 29.75 | 20.0 | 0 |
| C — tìm kiếm ràng buộc, Pareto ON (đã sửa) | 18,173,063 | 299,099 | 3,736 | 98.35% | 2.84 | 24.15 | 15.8 | 0 |
| C0 — Pareto ON trước khi sửa (tắt chứng minh CPU–GPU) | 18,173,063 | 293,098 | 4,255 | 98.39% | 2.83 | 23.74 | 15.6 | 0 |

**Tách hai nguồn giảm không gian tìm kiếm** (cùng bộ ca):

- Cắt nhánh theo ràng buộc + rút gọn đại số CASE/COOLER (B so với lý thuyết): giảm **97.82%** (18,173,063 → 395,494 tổ hợp).
- Pareto Pruning bổ sung trên đó (C so với B): giảm thêm **24.37%** (395,494 → 299,099), tổng thời gian B/C = **1.26×**, median từng ca = **1.02×**.
- Brute Force chỉ khả thi vì catalog nhỏ; thời gian của nó không so sánh được về tỷ lệ với B/C (nó không dùng cắt nhánh nào).

### Theo nhóm ca

| Nhóm | Ca | Có nghiệm | Đánh giá B | Đánh giá C | Loại bởi Pareto | Giảm C vs B | Tối ưu B | Tối ưu C | Tối ưu C0 (trước sửa) | Gap max C0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random seed (100 catalog × 5 profile × 2 ngân sách) | 1000 | 790 | 85,700 | 58,775 | 1,630 | 31.42% | 2370/2370 | 2370/2370 | 2366/2370 | 2.229% |
| Tất cả 12 profile (24 catalog) | 288 | 180 | 20,748 | 13,888 | 382 | 33.06% | 534/534 | 534/534 | 534/534 | 0.000% |
| Edge: nhiều socket | 120 | 94 | 7,680 | 6,031 | 132 | 21.47% | 282/282 | 282/282 | 282/282 | 0.000% |
| Edge: RAM (kit/dimm/ECC/slot) | 120 | 74 | 6,264 | 4,621 | 162 | 26.23% | 222/222 | 222/222 | 222/222 | 0.000% |
| Edge: PSU sát công suất | 120 | 100 | 11,292 | 8,328 | 174 | 26.25% | 300/300 | 300/300 | 300/300 | 0.000% |
| Edge: kích thước GPU/case | 120 | 100 | 9,582 | 6,278 | 196 | 34.48% | 300/300 | 300/300 | 300/300 | 0.000% |
| Edge: phạt cân bằng CPU–GPU | 300 | 300 | 1,800 | 932 | 431 | 48.22% | 900/900 | 900/900 | 849/900 | 5.814% |
| Ràng buộc: khóa GPU NVIDIA | 40 | 26 | 1,512 | 1,240 | 42 | 17.99% | 78/78 | 78/78 | 78/78 | 0.000% |
| Ràng buộc: khóa CPU AMD | 40 | 30 | 2,971 | 2,193 | 46 | 26.19% | 90/90 | 90/90 | 88/90 | 0.505% |
| Ràng buộc: ghim CPU | 40 | 26 | 1,223 | 984 | 46 | 19.54% | 78/78 | 78/78 | 76/78 | 0.116% |
| Ràng buộc: đã có GPU | 40 | 33 | 1,523 | 1,120 | 39 | 26.46% | 99/99 | 99/99 | 96/99 | 1.138% |
| Ràng buộc: khóa Micro-ATX | 40 | 22 | 2,241 | 1,823 | 39 | 18.65% | 66/66 | 66/66 | 64/66 | 0.505% |
| Ràng buộc: ưu tiên mềm NVIDIA | 40 | 35 | 4,871 | 3,776 | 39 | 22.48% | 105/105 | 105/105 | 105/105 | 0.000% |
| Ràng buộc: profile phụ | 40 | 35 | 4,871 | 3,742 | 42 | 23.18% | 105/105 | 105/105 | 104/105 | 0.382% |
| Catalog thật (lấy mẫu con, điểm proxy) | 120 | 112 | 116,608 | 81,184 | 220 | 30.38% | 336/336 | 336/336 | 326/336 | 2.856% |
| Catalog thật (lấy mẫu con, không điểm) | 120 | 112 | 116,608 | 104,184 | 116 | 10.65% | 0/0 | 0/0 | 0/0 | 0.000% |

## 5. Tác động của lỗi và của bản sửa

Với **C0** (cùng mã nhưng tắt bước chứng minh cân bằng CPU–GPU, tái hiện lỗi gốc): **42/2588** ca mất nghiệm tối ưu ở ít nhất một mục tiêu (phân bố: Ràng buộc: khóa CPU AMD=1, Ràng buộc: khóa Micro-ATX=1, Ràng buộc: đã có GPU=1, Ràng buộc: ghim CPU=1, Ràng buộc: profile phụ=1, Edge: phạt cân bằng CPU–GPU=29, Random seed (100 catalog × 5 profile × 2 ngân sách)=4, Catalog thật (lấy mẫu con, điểm proxy)=4). Với **C** (đã sửa): **0** ca. Lưu ý C0 chỉ tắt phần chứng minh CPU–GPU; các rào chắn RAM/ECC/cooler vẫn bật nên con số trên chỉ đo riêng lỗi cân bằng.

Năm ca có gap lớn nhất của C0 (có thể tái lập bằng `case_id` qua seed trong `datasets.py`):

| case_id | gap tối đa của C0 |
|---|---:|
| penalty-014-GAMING_ESPORTS | 5.814% |
| penalty-054-GAMING_ESPORTS | 3.917% |
| penalty-040-GAMING_ESPORTS | 3.888% |
| penalty-049-GAMING_ESPORTS | 3.695% |
| penalty-044-GAMING_ESPORTS | 3.664% |

## 6. Catalog thật (không vét cạn được)

Snapshot catalog của repo có 2.355 sản phẩm; số tổ hợp lý thuyết ~2×10¹⁷ nên Brute Force không khả thi. Catalog production **không lưu điểm benchmark** (`performance_score`), nên có hai chế độ: *không điểm* (dữ liệu nguyên trạng) và *điểm proxy* (percentile 30–98 suy từ thông số: lõi×xung, xung×bus×√VRAM, tốc độ RAM, tốc độ đọc SSD; giá và mọi thông số tương thích giữ nguyên). Điểm proxy **không phải** benchmark thật; chúng chỉ để kiểm tra hiệu năng/hành vi của pruning trên cấu trúc giá–thông số thật.

| Catalog | Profile | Ngân sách | Lý thuyết | Pool B → C | Đánh giá B | Đánh giá C | Hoàn tất B/C | Thời gian B (s) | Thời gian C (s) | B/C | Điểm BALANCED C so với B |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| real_unscored | GAMING_1440P | 15tr | 2.09e+17 | 1109 → 802 | 31,203 | 11,952 | không/không | 1.21 | 1.06 | 1.14× | n/a |
| real_unscored | GAMING_1440P | 25tr | 2.09e+17 | 1233 → 924 | 250,000 | 250,000 | không/không | 4.35 | 5.26 | 0.83× | n/a |
| real_unscored | GAMING_1440P | 40tr | 2.09e+17 | 1322 → 1012 | 250,000 | 250,000 | không/không | 4.13 | 5.50 | 0.75× | n/a |
| real_unscored | OFFICE_BUDGET | 15tr | 2.09e+17 | 1109 → 802 | 250,000 | 33,108 | không/không | 4.10 | 1.35 | 3.04× | n/a |
| real_unscored | OFFICE_BUDGET | 25tr | 2.09e+17 | 1233 → 924 | 250,000 | 250,000 | không/không | 3.98 | 5.02 | 0.79× | n/a |
| real_unscored | OFFICE_BUDGET | 40tr | 2.09e+17 | 1322 → 1012 | 250,000 | 250,000 | không/không | 4.07 | 5.21 | 0.78× | n/a |
| real_proxy_scored | GAMING_1440P | 15tr | 2.09e+17 | 1109 → 680 | 31,203 | 7,605 | không/không | 1.01 | 0.99 | 1.02× | -4.19% |
| real_proxy_scored | GAMING_1440P | 25tr | 2.09e+17 | 1233 → 772 | 250,000 | 250,000 | không/không | 8.95 | 6.45 | 1.39× | +1.99% |
| real_proxy_scored | GAMING_1440P | 40tr | 2.09e+17 | 1322 → 860 | 250,000 | 250,000 | không/không | 13.28 | 13.31 | 1.00× | +4.93% |
| real_proxy_scored | OFFICE_BUDGET | 15tr | 2.09e+17 | 1109 → 645 | 250,000 | 16,341 | không/không | 13.96 | 1.66 | 8.40× | +0.28% |
| real_proxy_scored | OFFICE_BUDGET | 25tr | 2.09e+17 | 1233 → 689 | 250,000 | 250,000 | không/không | 10.78 | 11.70 | 0.92× | +11.34% |
| real_proxy_scored | OFFICE_BUDGET | 40tr | 2.09e+17 | 1322 → 742 | 250,000 | 250,000 | không/không | 11.00 | 11.65 | 0.94× | +24.14% |

Ghi chú: ở chế độ *không điểm*, optimizer không thể xếp hạng (mọi điểm là n/a) nên chỉ so sánh được kích thước tìm kiếm và thời gian; `Hoàn tất = không` nghĩa là enumeration dừng do `max_evaluations` hoặc do chiến lược envelope-first dừng sớm. Cột cuối là (điểm C − điểm B)/điểm B: khi cả hai chưa hoàn tất, dấu của chênh lệch chỉ phản ánh việc hai bên duyệt các tập con khác nhau.


### Nâng giới hạn đánh giá (max_evaluations)

| Cấu hình | Giới hạn | Đã đánh giá | Hoàn tất | Thời gian (s) | BALANCED |
|---|---:|---:|---|---:|---:|
| C — tìm kiếm ràng buộc, Pareto ON (đã sửa) (GAMING_1440P, 25tr) | 30,000,000 | 315,249 | không | 7.8 | 58.5 |
| B — tìm kiếm ràng buộc, Pareto OFF (GAMING_1440P, 25tr) | 30,000,000 | 9,040,991 | không | 260.6 | 58.5 |

**Chẩn đoán chênh lệch PERFORMANCE** (`diagnose_uncapped.py`, kết quả trong `results/diagnose_uncapped.txt`): ON 53.2282 so với OFF 54.6729 (9,040,991 tổ hợp, OFF thực chất đã duyệt toàn bộ không gian đã cắt ràng buộc). Build tối ưu của OFF có 2 linh kiện (CASE, PSU) không nằm trong pool sau Pareto; thay từng linh kiện đó bằng linh kiện trong pool thống trị nó cho điểm 54.6868, 54.6821 — **không thấp hơn** 54.6729. Vậy Pareto không loại mất nghiệm tối ưu; ON dừng sớm vì ở chế độ envelope-first lượt đầu đã đủ build cho cả ba mục tiêu nên nó trả kết quả ở đó, trong khi OFF phải duyệt tiếp lượt toàn bộ. Đây là hạn chế của chiến lược dừng sớm (ghi ở ISSUE-207 là việc cần xử lý riêng), không phải lỗi dominance.


## 7. Phân tích độ nhạy — GAMING_1440P

Lưới: ngưỡng phạt {20, 25, 30} × dịch trọng số GPU↔CPU {−0.10, −0.05, 0, +0.05, +0.10} (tổng trọng số vẫn = 1, áp dụng cho cả ba mục tiêu), Pareto ON (đã sửa). 7.1: bốn ngân sách trên catalog thật với điểm proxy; 7.2: 60 catalog có phạt kích hoạt. Chỉ ghi lại bộ linh kiện được chọn, chênh lệch điểm CPU–GPU, tỷ trọng chi tiêu và độ ổn định.

Cấu hình hiện tại: ngưỡng 25.0, slope 0.4, mức phạt tối đa 12.0; trọng số gpu_perf/cpu_perf: PERFORMANCE 0.5/0.25; BALANCED 0.35/0.2; UPGRADE_FRIENDLY 0.15/0.1.

### 7.1 Catalog thật (điểm proxy)

Bộ linh kiện được chọn ở cấu hình hiện tại (ngưỡng 25, không dịch trọng số), mục tiêu BALANCED:

| Ngân sách | GPU | CPU | Chênh lệch điểm CPU–GPU | Chi GPU | Chi CPU |
|---:|---|---|---:|---:|---:|
| 20tr | Card màn hình Gigabyte Radeon RX 7600 Gaming OC  | CPU Intel Core I5 14400 - Tray (Up To  | 6.5 | 40% | 25% |
| 30tr | Card màn hình NEO FORZA GeForce RTX 3080 10GB LH | CPU Intel Core i5 14400F - TRAY (Up To | 10.5 | 49% | 15% |
| 40tr | Card màn hình ASROCK AMD Radeon RX 7800 XT Phant | CPU Intel Core I5 14400 (Up To 4.70GHz | 17.6 | 43% | 17% |
| 60tr | Card màn hình ASROCK AMD Radeon RX 9070 XT Taich | Ultra 5 245K | 18.4 | 47% | 13% |

So với cấu hình hiện tại, trong **56** cấu hình lân cận (ngưỡng × dịch trọng số × ngân sách):

| Mục tiêu | Giữ nguyên bộ linh kiện | Đổi |
|---|---:|---|
| PERFORMANCE | 56/56 | không đổi |
| BALANCED | 56/56 | không đổi |
| UPGRADE_FRIENDLY | 53/56 | 20tr thr=20 shift=+0.10 → GPU Card màn hình Gigabyte Radeon ; 20tr thr=25 shift=+0.10 → GPU Card màn hình Gigabyte Radeon ; 20tr thr=30 shift=+0.10 → GPU Card màn hình Gigabyte Radeon  |

**Nhận xét quan trọng:** chênh lệch điểm CPU–GPU lớn nhất của mọi build được chọn là **18.7** điểm — thấp hơn cả ngưỡng nhỏ nhất (20). Nghĩa là trên catalog/điểm proxy này hàm phạt không hề tác động, nên độ ổn định cao ở đây **không** chứng minh tham số hợp lý; nó chỉ cho thấy phép thử không phân biệt được. Vì vậy có thêm phép thử 7.2 nơi phạt thực sự bị kích hoạt.

### 7.2 Họ catalog có phạt kích hoạt (60 seed, ngân sách 40tr, mục tiêu theo từng cột)

Tỷ lệ seed mà GPU được chọn giống cấu hình hiện tại (ngưỡng 25, không dịch):

| Ngưỡng | Dịch trọng số GPU | PERFORMANCE | BALANCED | UPGRADE_FRIENDLY |
|---:|---:|---:|---:|---:|
| 20 | -0.10 | 60/60 | 52/60 | 48/60 |
| 20 | -0.05 | 60/60 | 53/60 | 51/60 |
| 20 | +0.00 | 60/60 | 55/60 | 51/60 |
| 20 | +0.05 | 60/60 | 59/60 | 51/60 |
| 20 | +0.10 | 60/60 | 59/60 | 54/60 |
| 25 | -0.10 | 60/60 | 59/60 | 54/60 |
| 25 | -0.05 | 60/60 | 59/60 | 57/60 |
| 25 | +0.00 | 60/60 | 60/60 | 60/60 |
| 25 | +0.05 | 60/60 | 59/60 | 60/60 |
| 25 | +0.10 | 60/60 | 59/60 | 59/60 |
| 30 | -0.10 | 60/60 | 59/60 | 58/60 |
| 30 | -0.05 | 60/60 | 59/60 | 58/60 |
| 30 | +0.00 | 60/60 | 59/60 | 58/60 |
| 30 | +0.05 | 60/60 | 59/60 | 57/60 |
| 30 | +0.10 | 60/60 | 59/60 | 57/60 |

Đây là mô tả độ nhạy của lựa chọn, **không** phải xếp hạng tham số: không có ground truth độc lập về "GPU nào đúng" cho từng seed, và chọn tham số bằng chính hàm điểm đang được tinh chỉnh là lập luận vòng.


## 8. Hạn chế

- Brute Force chỉ chạy trên catalog nhỏ (≤ ~26 nghìn tổ hợp thô mỗi ca). Kết quả là bằng chứng thực nghiệm trên các tập kiểm tra này, **không** phải chứng minh tối ưu toàn cục; tính đúng đắn dựa vào chứng minh trong mục 2 và được kiểm bằng các test hồi quy.
- Catalog thật chạm giới hạn `max_evaluations` (và chiến lược envelope-first) nên **không** vét cạn; B và C đều là tìm kiếm có giới hạn, chênh lệch điểm giữa hai bên khi chạm giới hạn phản ánh việc hai phương pháp duyệt các tập con khác nhau, không phải sai số của Pareto.
- Điểm proxy trên catalog thật không phải benchmark; phân tích độ nhạy không có ground truth độc lập về "cấu hình tốt nhất". Vì vậy báo cáo **không kết luận** ngưỡng/trọng số nào tốt nhất — chỉ mô tả mức ổn định. Dùng chính hàm điểm đã tinh chỉnh để chọn tham số sẽ là lập luận vòng.
- C0 chỉ tái hiện lỗi cân bằng CPU–GPU; các lỗ hổng RAM/ECC/cooler nêu trong ISSUE-207 được bảo vệ bằng test đơn vị, không đo bằng tỷ lệ lỗi trước/sau.
- Điểm tổng được làm tròn 4 chữ số; chứng minh dominance dùng giá trị chưa làm tròn với dung sai 1e-9. Hai nghiệm khác nhau cách nhau < 1e-6 được coi là hòa.
- Thời gian đo trên một máy, một tiến trình, Python thuần; chỉ có giá trị tương đối.
- Brute Force chia sẻ `score_build`, `check_compatibility_status` và `calculate_power_estimate` với optimizer; lỗi trong các hàm đó sẽ không bị benchmark này phát hiện.

## 9. Tái lập

```bash
cd ai-service
export UV_CACHE_DIR=/tmp/pc-shopping-uv-cache PYTHONPATH=.
uv run python -m benchmark.pc_pareto.run correctness   # ~10 phút
uv run python -m benchmark.pc_pareto.run real          # ~6 phút
uv run python -m benchmark.pc_pareto.run sensitivity
uv run python -m benchmark.pc_pareto.run uncapped --cap 30000000
uv run python -m benchmark.pc_pareto.report            # sinh lại REPORT.md
```


## 10. Câu trả lời cho hội đồng (~1 phút)

> Hệ thống chọn cấu hình PC bằng tìm kiếm tổ hợp có ràng buộc, và dùng Pareto Pruning để bỏ các linh kiện chắc chắn không tốt hơn. Em phát hiện một lỗi: khi chấm điểm có phạt lệch CPU–GPU, một GPU mạnh hơn lại có thể làm điểm cả cấu hình thấp đi, nên cắt tỉa theo hiệu năng đơn thuần có thể loại mất nghiệm tối ưu. Em sửa bằng cách chỉ loại khi chứng minh được phần điểm tăng thêm bù được phần phạt, và vá thêm vài lỗ hổng tương thích RAM, ECC và tản nhiệt.
>
> Để kiểm chứng, em viết một bộ vét cạn độc lập duyệt toàn bộ tổ hợp làm chuẩn, so với tìm kiếm có và không cắt tỉa trên 2588 ca (catalog ngẫu nhiên có seed, các ca biên, ràng buộc người dùng, mẫu con catalog thật). Bản sửa tìm đúng tối ưu 5865/5865 lần, không vi phạm ràng buộc nào; bản lỗi cũ sai ở 42 ca, lệch tối đa 5.8% điểm. Về hiệu quả, phần lớn việc giảm không gian tìm kiếm (97.82%) đến từ cắt nhánh theo ràng buộc; Pareto giảm thêm khoảng 24% số tổ hợp, nhanh hơn 1.26 lần.
>
> Em muốn nói rõ giới hạn: đây là bằng chứng thực nghiệm trên các tập kiểm tra hữu hạn chứ không phải chứng minh tối ưu toàn cục; catalog thật quá lớn để vét cạn và production chưa có điểm benchmark thật, nên em dùng điểm proxy. Thí nghiệm nâng giới hạn cho thấy điểm hiệu năng của chế độ ON thấp hơn OFF (53.23 so với 54.67) ở một ca catalog thật vì chiến lược dừng sớm của tìm kiếm, chứ không phải do Pareto loại nhầm — nhưng đó là hạn chế cần ghi nhận.
