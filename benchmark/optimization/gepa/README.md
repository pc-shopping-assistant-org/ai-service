# GEPA · Tool selection và Tool arguments

Thí nghiệm này đo lựa chọn tool ở lần gọi đầu tiên của Qwen. Mỗi lần đánh giá tạo
phản hồi mới bằng QwenAdapter. Policy cấp schema theo ngữ cảnh lượt đầu, không
chạy graph hay thực thi tool. Chỉ đoạn hướng dẫn chọn tool được thay thế, tối đa
bằng số byte UTF-8 của đoạn gốc. Không tự cập nhật prompt production.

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
`--execute` cũng kiểm tra trước khi đánh giá baseline và dừng nếu phản hồi
không đúng định dạng hoặc vượt ngân sách byte. Kiểm tra này chưa đánh giá chất lượng prompt.

GEPA dùng minibatch 2. Mỗi request, kể cả reflection, trừ một lượt trong
ngân sách chung. Runner có thể dừng sớm để đủ chỗ cho một vòng đầy đủ.
Khi hết thời gian, chỉ dùng trace để chẩn đoán. Không chọn prompt từ lần chạy dở.

## Đọc kết quả

`results/<timestamp>/result.json` lưu candidate, điểm validation, số lượt gọi
và trace chọn tool. Candidate đầu tiên là baseline. Chọn sai tool được 0 điểm
và `tool_arguments=null`. Chọn đúng tool được 0,5 điểm, cộng 0,5 khi tham số
qua schema và các điều kiện đã gắn nhãn về category, giá tối đa và dung lượng.
Chỉ tính tỷ lệ đúng tham số trên các lượt đã chọn đúng tool. Grounding và TSR
vẫn cần đo ở bước end-to-end.

8 câu train và 6 câu validation là dữ liệu tổng hợp riêng. Reflection chỉ nhận
hướng dẫn và trace train rút gọn. Validation được dùng để chọn candidate nên
không dùng lại làm test độc lập. Chỉ so sánh end-to-end sau khi review prompt,
giữ nguyên model, fixture, policy và submission mode trên các case chưa dùng.
