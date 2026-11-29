"""Explicit single-GPU QLoRA job; review gate runs before optional GPU imports."""

import argparse
from importlib import import_module
from pathlib import Path
from typing import Any

from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.training.artifacts import code_provenance, file_hash, write_json
from ai_service.training.dataset import DatasetSplit, load_dataset
from ai_service.training.export import build_example
from ai_service.training.qwen_config import QwenConfig
from ai_service.training.qwen_data import (
    IGNORE_LABEL,
    load_sft_jsonl_splits,
    tokenize_example,
)

_DOUBLE_PEFT_PREFIX = "base_model.model.base_model.model."
_SINGLE_PEFT_PREFIX = "base_model.model."


def normalize_peft_safetensors_prefixes(adapter_dir: Path) -> int:
    """Fix duplicated PEFT key prefixes on saved safetensors adapters when present."""
    safetensors_path = adapter_dir / "adapter_model.safetensors"
    if not safetensors_path.is_file():
        return 0
    try:
        st_torch = import_module("safetensors.torch")
    except (ImportError, KeyError):
        return 0
    tensors = st_torch.load_file(str(safetensors_path))
    bad_keys = [k for k in tensors if _DOUBLE_PEFT_PREFIX in k]
    if not bad_keys:
        return 0
    fixed = {
        k.replace(_DOUBLE_PEFT_PREFIX, _SINGLE_PEFT_PREFIX): v
        for k, v in tensors.items()
    }
    st_torch.save_file(fixed, str(safetensors_path))
    return len(bad_keys)


def _build_masked_loss_trainer(base_trainer_cls: type[Any], torch: Any) -> type[Any]:
    """Project lm_head and compute cross-entropy only on supervised tokens to cut VRAM."""

    class MaskedLossSFTTrainer(base_trainer_cls):  # type: ignore[valid-type, misc]
        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            labels = inputs.get("labels")
            if labels is None:
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )
            unwrapped = model.module if hasattr(model, "module") else model
            base_causal = (
                unwrapped.get_base_model()
                if hasattr(unwrapped, "get_base_model")
                else unwrapped
            )
            outputs = base_causal.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                use_cache=False,
            )
            hidden_states = outputs[0]
            shift_hidden = hidden_states[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            valid_mask = shift_labels != IGNORE_LABEL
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
                    loss = torch.nn.functional.cross_entropy(
                        logits, shift_labels[valid_mask]
                    )
            else:
                loss = shift_hidden.sum() * 0.0
            return (loss, outputs) if return_outputs else loss

    return MaskedLossSFTTrainer


def _load_training_splits(
    directory: Path,
) -> tuple[dict[DatasetSplit, list[dict[str, Any]]], dict[str, Any]]:
    if (directory / "train.jsonl").is_file() and not (
        directory / "manifest.json"
    ).is_file():
        raw_splits, paths = load_sft_jsonl_splits(directory)
        examples = {
            DatasetSplit.TRAIN: raw_splits["train"],
            DatasetSplit.VALIDATION: raw_splits["validation"],
        }
        metadata: dict[str, Any] = {
            "source_format": "sft_jsonl",
            "files": {name: file_hash(path) for name, path in paths.items()},
            "counts": {split.value: len(rows) for split, rows in examples.items()},
        }
        return examples, metadata
    loaded = load_dataset(directory, require_approved=True)
    examples = {
        split: [
            build_example(sample, loaded.snapshots[sample.snapshot_id])
            for sample in loaded.samples
            if sample.split == split
        ]
        for split in (DatasetSplit.TRAIN, DatasetSplit.VALIDATION)
    }
    if not all(examples.values()):
        raise ValueError("TRAIN_AND_VALIDATION_REQUIRED")
    return examples, loaded.manifest.model_dump(mode="json")


def train(directory: Path, output: Path, config: QwenConfig) -> dict[str, Any]:
    examples, dataset_meta = _load_training_splits(directory)
    if output.exists():
        raise FileExistsError(output)
    # Keep these packages out of server import/lifecycle and normal CI installs.
    torch = import_module("torch")
    transformers = import_module("transformers")
    datasets = import_module("datasets")
    peft = import_module("peft")
    trl = import_module("trl")
    if not torch.cuda.is_available():
        raise ValueError("QLORA_REQUIRES_CUDA")
    transformers.set_seed(config.seed)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        config.model_id, revision=config.model_revision
    )
    if getattr(tokenizer, "pad_token", None) is None and hasattr(
        tokenizer, "eos_token"
    ):
        tokenizer.pad_token = tokenizer.eos_token
    tokenized = {
        split: [
            tokenize_example(example, tokenizer, max_length=config.max_length)
            for example in rows
        ]
        for split, rows in examples.items()
    }
    output.mkdir(parents=True, exist_ok=False)
    provenance = code_provenance()
    run = {
        "schema_version": 1,
        "config": config.model_dump(mode="json"),
        "dataset": dataset_meta,
        "code": provenance,
        "request_hashes": {
            example["sample_id"]: example["request_hash"]
            for rows in examples.values()
            for example in rows
        },
        "chat_template_hash": canonical_hash(tokenizer.chat_template),
        "compute_dtype": str(dtype),
        "gpu": torch.cuda.get_device_name(0),
    }
    write_json(output / "run.json", run)
    model_kwargs: dict[str, Any] = {
        "revision": config.model_revision,
        "device_map": {"": 0},
        "dtype": dtype,
    }
    if config.load_in_4bit:
        model_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    if config.attn_implementation is not None:
        model_kwargs["attn_implementation"] = config.attn_implementation
    model = transformers.AutoModelForCausalLM.from_pretrained(
        config.model_id,
        **model_kwargs,
    )
    model.config.use_cache = False
    if config.load_in_4bit:
        model = peft.prepare_model_for_kbit_training(
            model, gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    elif hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    arguments = trl.SFTConfig(
        output_dir=str(output / "checkpoints"),
        max_length=None,
        dataset_kwargs={"skip_prepare_dataset": True},
        packing=False,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        lr_scheduler_type=config.lr_scheduler_type,
        warmup_ratio=config.warmup_ratio,
        optim=config.optim,
        num_train_epochs=config.epochs,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        logging_steps=1,
        seed=config.seed,
        data_seed=config.seed,
        report_to="none",
        push_to_hub=False,
    )
    collator_kwargs: dict[str, Any] = {"label_pad_token_id": IGNORE_LABEL}
    if config.pad_to_multiple_of is not None:
        collator_kwargs["pad_to_multiple_of"] = config.pad_to_multiple_of
    trainer_cls = _build_masked_loss_trainer(trl.SFTTrainer, torch)
    trainer = trainer_cls(
        model=model,
        args=arguments,
        processing_class=tokenizer,
        train_dataset=datasets.Dataset.from_list(tokenized[DatasetSplit.TRAIN]),
        eval_dataset=datasets.Dataset.from_list(tokenized[DatasetSplit.VALIDATION]),
        data_collator=transformers.DataCollatorForSeq2Seq(tokenizer, **collator_kwargs),
    )
    result = trainer.train()
    adapter_dir = output / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(adapter_dir)
    normalized_keys = normalize_peft_safetensors_prefixes(adapter_dir)
    adapter_files = {
        path.name: file_hash(path) for path in adapter_dir.iterdir() if path.is_file()
    }
    manifest = {
        **run,
        "adapter_files": adapter_files,
        "normalized_peft_prefix_keys": normalized_keys,
        "metrics": result.metrics,
        "selection": "minimum validation eval_loss; not a semantic promotion gate",
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        train(
            args.directory,
            args.output,
            QwenConfig.model_validate_json(args.config.read_bytes()),
        )
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"TRAINING_FAILED: {error}\n")
    print(
        f"Adapter saved to {args.output / 'adapter'}; no runtime promotion performed."
    )


if __name__ == "__main__":
    main()
