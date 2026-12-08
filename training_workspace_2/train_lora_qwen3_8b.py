import os
import gc
import json

# Thiết lập chống phân mảnh VRAM TRƯỚC khi import torch
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from datasets import Dataset
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

# 1. Dọn sạch bộ nhớ VRAM bị treo
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

# ==============================================================================
# 1. CẤU HÌNH MODEL VÀ PATH
# ==============================================================================
MODEL_ID = "Qwen/Qwen3-8B"
TRAIN_FILE = "train.jsonl"
OUTPUT_DIR = "./gearpc_qwen_lora_4bit"

print(f"🚀 Bắt đầu chuẩn bị huấn luyện LoRA 4-bit cho mô hình: {MODEL_ID}")

# ==============================================================================
# 2. LOAD TOKENIZER VÀ TOKENIZE DATASET TRỰC TIẾP
# ==============================================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def load_and_tokenize_jsonl(filepath, max_length=8192):
    data = []
    total_samples = 0
    skipped_empty_labels = 0
    total_assistant_tokens = 0
    start_tag = "<|im_start|>assistant\n"
    end_tag = "<|im_end|>"

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            # 1. Format với Qwen Chat Template đầy đủ tools
            formatted_text = tokenizer.apply_chat_template(
                item["messages"],
                tools=item.get("tools"),
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False
            )
            # 2. Tokenize toàn bộ chuỗi (không bị cắt cụt vì max_length=8192)
            encoded = tokenizer(
                formatted_text,
                truncation=True,
                max_length=max_length,
                padding=False
            )
            input_ids = encoded["input_ids"]
            # 3. Prompt Masking: Khởi tạo tất cả labels = -100
            labels = [-100] * len(input_ids)

            # 4. Chỉ tính loss trên lượt Assistant cuối cùng (target quyết định của mẫu)
            start_idx = formatted_text.rfind(start_tag)
            if start_idx != -1:
                content_start = start_idx + len(start_tag)
                end_idx = formatted_text.find(end_tag, content_start)
                if end_idx == -1:
                    end_idx = len(formatted_text)
                else:
                    end_idx = end_idx + len(end_tag)

                prefix_ids = tokenizer.encode(formatted_text[:content_start], add_special_tokens=False)
                turn_ids = tokenizer.encode(formatted_text[:end_idx], add_special_tokens=False)

                turn_start_tok = len(prefix_ids)
                turn_end_tok = min(len(turn_ids), len(input_ids))

                sample_tokens = 0
                for i in range(turn_start_tok, turn_end_tok):
                    labels[i] = input_ids[i]
                    total_assistant_tokens += 1
                    sample_tokens += 1
            else:
                sample_tokens = 0

            if sample_tokens == 0:
                skipped_empty_labels += 1
                continue

            encoded["labels"] = labels
            data.append(encoded)
            total_samples += 1

    print(f"   -> Nạp {total_samples} mẫu (bỏ qua {skipped_empty_labels} mẫu 0 label tokens), tổng {total_assistant_tokens} tokens mục tiêu huấn luyện.")
    return Dataset.from_list(data)

print("📦 Đang nạp và mã hóa dữ liệu (Áp dụng Assistant Masking & Max Length 8192)...")
train_dataset = load_and_tokenize_jsonl(TRAIN_FILE)
print(f"✅ Đã nạp thành công: {len(train_dataset)} mẫu Train.")

# ==============================================================================
# 3. LOAD BASE MODEL VỚI LƯỢNG HÓA 4-BIT (NF4)
# ==============================================================================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

if "model" not in globals() or model is None:
    print("⏳ Đang tải mô hình vào GPU...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="sdpa",
        trust_remote_code=True
    )
else:
    print("ℹ️ Sử dụng mô hình đã load sẵn trong bộ nhớ.")

# ==============================================================================
# 4. CHUẨN BỊ MÔ HÌNH VÀ THIẾT LẬP LoRA
# ==============================================================================
model.config.use_cache = False
model.train()
if not hasattr(model, "peft_config"):
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )

    model = get_peft_model(model, peft_config)
print("\n🎯 Số lượng tham số LoRA cần huấn luyện:")
model.print_trainable_parameters()

# ==============================================================================
# 5. DATA COLLATOR, TRAINING ARGUMENTS & MASKED LOSS TRAINER
# ==============================================================================
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    pad_to_multiple_of=8,
    return_tensors="pt",
    padding=True
)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,        # Effective Batch Size = 1 * 8 = 8
    learning_rate=2e-4,
    num_train_epochs=3,
    lr_scheduler_type="cosine",
    warmup_steps=32,                      # ~5% warmup cho 634 steps (1,690 mẫu x 3 epochs)
    logging_strategy="steps",
    logging_steps=5,
    save_strategy="epoch",
    fp16=False,
    bf16=True,
    optim="paged_adamw_8bit",
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    report_to="none"
)

class MaskedLossTrainer(Trainer):
    """Chỉ chiếu lm_head và tính CrossEntropyLoss tại các token labels != -100 để giảm mạnh VRAM."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        if labels is None:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        unwrapped = model.module if hasattr(model, "module") else model
        base_causal = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
        outputs = base_causal.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            use_cache=False,
        )   
        hidden_states = outputs[0]
        shift_hidden = hidden_states[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        valid_mask = shift_labels != -100
        if valid_mask.any():
            logits = base_causal.lm_head(shift_hidden[valid_mask]).float()
            if num_items_in_batch is not None:
                loss = (
                    torch.nn.functional.cross_entropy(
                        logits, shift_labels[valid_mask], reduction="sum"
                    )
                    / num_items_in_batch
                )
            else:
                loss = torch.nn.functional.cross_entropy(logits, shift_labels[valid_mask])
        else:
            loss = shift_hidden.sum() * 0.0
        return (loss, outputs) if return_outputs else loss


class PrintStepLossCallback(TrainerCallback):
    """In trực tiếp train_loss theo từng step lên Colab stdout."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or not state.is_local_process_zero:
            return
        if "loss" in logs:
            print(
                f"Step {state.global_step}/{state.max_steps} "
                f"(Epoch {state.epoch:.2f}) | train_loss={logs['loss']:.4f} | lr={logs.get('learning_rate', 0):.2e}"
            )
        elif "eval_loss" in logs:
            print(
                f"📊 Eval @ Step {state.global_step} (Epoch {state.epoch:.2f}) | eval_loss={logs['eval_loss']:.4f}"
            )


if training_args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

trainer = MaskedLossTrainer(
    model=model,
    train_dataset=train_dataset,
    data_collator=data_collator,
    args=training_args,
    callbacks=[PrintStepLossCallback()],
)

print("\n🔥 Bắt đầu quá trình huấn luyện QLoRA 4-bit trên GPU A100 (1,690 mẫu x 3 epochs)...")
trainer.train()

# ==============================================================================
# 6. LƯU LORA WEIGHTS & TỰ ĐỘNG CHUẨN HÓA TIỀN TỐ SAFETENSORS
# ==============================================================================
final_lora_path = f"{OUTPUT_DIR}/final_adapter"
trainer.model.save_pretrained(final_lora_path)
tokenizer.save_pretrained(final_lora_path)
print(f"\n🎉 HUẤN LUYỆN HOÀN TẤT! Đã lưu LoRA weights vào: {final_lora_path}")

# Tự động fix lỗi PEFT double prefix 'base_model.model.' ngay khi lưu
safetensors_path = os.path.join(final_lora_path, "adapter_model.safetensors")
if os.path.exists(safetensors_path):
    from safetensors.torch import load_file, save_file
    tensors = load_file(safetensors_path)
    bad_keys = [k for k in tensors.keys() if "base_model.model.base_model.model." in k]
    if bad_keys:
        print(f"🔧 Đang tự động chuẩn hóa tiền tố PEFT ({len(bad_keys)} keys bị lặp)...")
        new_tensors = {}
        for k, v in tensors.items():
            new_k = k.replace("base_model.model.base_model.model.", "base_model.model.")
            new_tensors[new_k] = v
        save_file(new_tensors, safetensors_path)
        print("✅ Đã chuẩn hóa prefix cho adapter_model.safetensors thành công!")
