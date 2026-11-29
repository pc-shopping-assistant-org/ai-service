# Qwen training assets

Hướng dẫn chuẩn: [Qwen baseline → SFT/QLoRA → evaluate → serving](../../docs/04-ai/training.md).
[Plan và tiến độ](../../docs/04-ai/training-plan.md) · [Evaluation rubric](../../docs/06-evaluation/evaluation-plan.md).

| Asset | Vai trò |
| --- | --- |
| qwen3-8b.json | Pinned model revision, QLoRA 4-bit batch/context/LoRA/decoding config |
| qwen3-8b-a100-bf16.json | BF16 LoRA (`load_in_4bit: false`, `adamw_torch_fused`, `batch_size: 2`, `grad_accum: 8`, `group_by_length: true`, `tf32: true`, `eval_steps: 50`, `early_stopping_patience: 3`) cho A100 80GB / H100 (có thể đổi `attn_implementation` sang `"flash_attention_2"` khi cài `flash-attn`) |
| serving-requirements.txt | vLLM pin cho môi trường serving riêng |
| pilot-v1/ | 51 authored DRAFT labels, snapshots và manifest; chưa được duyệt |
| artifacts/ | Local outputs được git-ignore; không có sẵn trained weights |

Python commands nằm trực tiếp ở `training/` (top-level package, tách khỏi runtime `src/ai_service/`): dataset validation, export,
inference, train, publish, compare và serve. Normal CI không chạy GPU jobs.
`python -m training.train <dataset_dir> --config training/qwen3-8b.json --output <out> [--resume] [--flash-attn] [--packing] [--liger-kernel]`
hỗ trợ cả thư mục dataset đã duyệt (`manifest.json`) lẫn thư mục SFT JSONL đã export sẵn
(`train.jsonl` + `val.jsonl` / `validation.jsonl`, ví dụ `training_workspace_2/data/merged_sft`),
in thống kê token (`p50/p95/max`) trước khi nạp weights, tự áp dụng `MaskedLossSFTTrainer` (tiết kiệm VRAM),
`group_by_length`, `weight_decay`, `tf32` (BF16), `eval_steps`/early stopping tùy chọn, hỗ trợ `--resume` từ checkpoint gần nhất, và tự
chuẩn hóa double prefix PEFT trong `adapter_model.safetensors`.
Các cờ tăng tốc tùy chọn (`--flash-attn`, `--packing`, `--liger-kernel`) đều kiểm tra tương thích trước khi nạp model (báo lỗi rõ nếu thiếu package, GPU < SM 8.0, bật `--packing` mà thiếu `--flash-attn`, hoặc bật `--liger-kernel` trên config 4-bit).
`python -m training.evaluation <sft_dir> --split test --responses <preds.jsonl> --run-config <run.json> --output <report.json>`
chấm hành vi trực tiếp trên `test.jsonl` (wire contract, `quote_span`, đúng tên tool, đúng `(subject, predicate, operator)` và tập `saved_build`), tương thích với `python -m training.compare`.
`HF_TOKEN=... python -m training.publish <artifact_dir> --config training/qwen3-8b.json --repo-id <owner>/<repo> [--merge] [--revision-tag v1.0.0] --execute`
chuẩn hóa PEFT prefix (và tùy chọn `--merge` vào base BF16 gốc), đẩy lên Hugging Face (mặc định dry-run & repo `private`). Sau đó chạy vLLM trực tiếp từ HF qua `python -m training.serve --config training/qwen3-8b.json --adapter-repo <owner>/<repo>` (hoặc `--merged-repo`).

Canonical exporter không xuất test targets thành SFT. Qwen preprocessing giữ
native chat template, schema context và loss ở completion cuối; không silently
truncate. Chỉ inference/train chủ động mới gọi serving/tải weights. serve mặc định
chỉ in command, cần --execute để chạy. Không có automatic approval/promotion.

Code tests không thay thế native tokenizer, GPU/vLLM smoke hoặc semantic review.

ReAct export hiện dùng `text-native-controls-v2`: plain text hoặc native control/tool
call, không JSON FlexibleDecision. Manifest ghi protocol; artifacts/adapter cũ cần
regenerate/retrain, không tự overwrite. Task/requirement targets và proposal control
trả quote; runtime tính source offsets. Pilot react-13/14/15 còn DRAFT cần review
context/nhãn clarification; exporter chặn action không có trong serving tools.
