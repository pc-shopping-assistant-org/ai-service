# GEPA · Tool selection và Tool arguments

Thí nghiệm đo quyết định đầu tiên của Qwen. Policy cấp schema theo ngữ cảnh
lượt đầu. Runner chỉ thay đoạn hướng dẫn chọn tool, giới hạn 250 byte UTF-8.
Không thực thi tool, chạy graph hoặc cập nhật prompt production.

1. So sánh prompt production và prompt đề xuất trên 6 câu train, mỗi prompt
   có 3 câu cần tool và 3 câu trả lời trực tiếp.
2. GEPA bắt đầu từ prompt đề xuất. Reflection chỉ nhận trace train.
   GEPA chọn ứng viên dựa trên 4 câu validation. Nếu mọi minibatch đều đạt
   điểm tối đa thì không có đề xuất mới.
3. So sánh ứng viên tốt nhất với production trên 4 câu giữ riêng, gồm
   2 câu cần tool và 2 câu không cần tool. Kết quả chỉ dùng để review.

## Chạy trong ai-service

```sh
uv pip install -r benchmark/optimization/gepa/requirements.txt
.venv/bin/python -m benchmark.optimization.gepa.optimize
.venv/bin/python -m pytest -q benchmark/optimization/gepa
```

Lệnh mặc định chỉ kiểm tra đầu vào. Test chạy thuật toán GEPA với hai model giả.
Muốn chạy thật, đặt `GEPA_REFLECTION_BASE_URL` (đến /v1), `GEPA_REFLECTION_MODEL`
và `GEPA_REFLECTION_API_KEY` cho endpoint tương thích OpenAI Chat Completions.
Target mặc định là qwen3:8b-16k trên Ollama local. Có thể đặt
`BENCHMARK_QWEN_BASE_URL` và `BENCHMARK_QWEN_API_KEY`.

```sh
.venv/bin/python -m benchmark.optimization.gepa.optimize --execute \
  --metrics 36 --requests 44 --seconds 1800
```

Với Ollama, dùng `--ollama-reflection` để gọi `/api/chat` với `think=false`.
Chạy riêng một request kiểm tra bằng `--check-reflection --ollama-reflection`.
`--execute` cũng kiểm tra sau A/B và trước GEPA. Runner dừng nếu phản hồi
không đúng định dạng hoặc vượt ngân sách byte. Kiểm tra này chưa đánh giá chất lượng prompt.

GEPA dùng minibatch 2. Giới hạn 44 request và 30 phút bao gồm cả reflection.
Runner bỏ qua instruction trùng và dừng sau ba đề xuất trùng liên tiếp.
Trong một lần chạy, cache dùng hash của instruction, messages, schema,
cấu hình model và seed của GEPA. Đánh giá chủ đích với `stability=True`
bỏ qua cache. Seed GEPA không bảo đảm model sinh cùng phản hồi.
Khi hết thời gian, chỉ dùng trace để chẩn đoán. Không chọn prompt từ lần chạy dở.

## Đọc kết quả

`results/<timestamp>/result.json` lưu candidate, điểm validation, số lượt gọi
và trace chọn tool. Trong `ab` và `independent`, hàng đầu là production.
Trong `candidates`, phần tử đầu là prompt đề xuất. Trả lời trực tiếp có nội
dung khi không cần tool được 1 điểm. Chọn sai tool được 0 điểm
và `tool_arguments=null`. Chọn đúng tool được 0,5 điểm, cộng 0,5 khi tham số
qua schema và các điều kiện đã gắn nhãn về category, giá tối đa và dung lượng.
Chỉ tính tỷ lệ đúng tham số trên các lượt đã chọn đúng tool. Grounding và TSR
vẫn cần đo ở bước end-to-end.

Tên và mã category dùng snapshot seed production sau V14. SSD và STORAGE
là hai mã khác nhau. Khi danh mục chưa tồn tại, có thể bỏ bộ lọc category
và tìm bằng từ khóa. Kiểm tra schema chưa xác minh đầy đủ tên model phần cứng
hay tính đúng đắn của câu trả lời trực tiếp.
