# E2E hội thoại dài

[cases.json](cases.json) có 10 kịch bản, mỗi kịch bản 8 lượt, chuyển thể từ tài liệu `docs/09-testing/13-long-conversations.md`. Mỗi case mở một cuộc hội thoại riêng. Các mẫu sản phẩm được gọi đích danh đều có trong `benchmark/fixtures/catalog_snapshot.json`. Runner kiểm tra UUID sản phẩm và tồn kho trên catalog live trước khi gửi chat.

Mỗi lượt build hoặc chỉnh cấu hình chỉ yêu cầu một việc trên cấu hình. Tra cứu sản phẩm, so sánh, kiểm tra tương thích và tổng kết phụ kiện nằm ở các lượt riêng. Case làm rõ yêu cầu hoàn thành các lượt tra cứu GPU trước khi bắt đầu build để các lượt chờ xác nhận chỉ tiếp tục luồng build.

## Chạy lại

Chạy từ thư mục `ai-service`. Cần Python có Playwright và Google Chrome. Mặc định runner gọi frontend local `http://localhost:3000` và Grafana local `http://localhost:3300`. Runner hỏi email và mật khẩu qua terminal, hoặc đọc `GEARPC_E2E_EMAIL` và `GEARPC_E2E_PASSWORD` từ môi trường. Cookie đăng nhập giữ trong bộ nhớ.

```powershell
python -m pip install playwright
python -X utf8 benchmark/e2e/run_live.py --workers 1 --turn-gap 7
python -X utf8 benchmark/e2e/run_live.py --case E2E-06 --workers 1 --turn-gap 7 --output benchmark/e2e/results/reload.json
```

Runner chọn **Gemini 3.1 Flash Lite** trong `/vi/assistant`, bấm **Gửi** trên giao diện và kiểm tra `model_id` của từng request. AI service cần nhận `AI_GEMINI_API_KEY` trong môi trường runtime. Nếu key đang ở `benchmark/.env` dưới tên `BENCHMARK_GEMINI_API_KEY`, nạp nó vào `AI_GEMINI_API_KEY` khi khởi động AI service. Runner chờ bản kết quả đã lưu của chính run đó và kiểm tra câu trả lời xuất hiện trong chat. E2E-06 tải lại trang trước lượt 5 rồi tiếp tục trên cùng `conversation_id`.

JSON trong `results/` ghi câu trả lời, sản phẩm, cấu hình trả về, trạng thái từng lượt và log Loki ghép bằng `run_id`. `contains` kiểm tra dấu hiệu nội dung trong câu trả lời, `proposal_values` kiểm tra dữ liệu đề xuất khi câu trả lời chỉ yêu cầu xác nhận, và `confirm_before` cho phép bấm đề xuất đang hiển thị trước lượt kế tiếp. Khi một lượt chưa có kết quả để tiếp tục hội thoại, các lượt sau được ghi vào `skipped_turns`. Case có `UPSTREAM_RATE_LIMIT` ở lượt chặn được đánh dấu `BLOCKED_PROVIDER`. Ô `grafana` rỗng nghĩa là không tìm được log của run trong khoảng truy vấn.

## Đối chiếu Grafana

Mở [PC Shopping - AI Runs local](http://localhost:3300/d/pcshop-ai), chọn thời gian thực thi, rồi nhập `trace_id` từ log trong JSON. Dùng **AI Step Summary** để theo dõi từng step và **Recent Errors Only** để tìm lỗi thực thi. Nếu step hoàn thành nhưng câu trả lời sai, kiểm tra câu trả lời và dữ liệu build được lưu trước khi phân loại nguyên nhân. Dùng `--site` và `--grafana` để chọn môi trường khác.
