"""Explicit single-GPU QLoRA job; review gate runs before optional GPU imports."""

import argparse
import json
from importlib import import_module
from pathlib import Path
from typing import Any

from ai_service.capabilities.assistant.provenance import canonical_hash
from training.artifacts import code_provenance, file_hash, write_json
from training.dataset import DatasetSplit, load_dataset
from training.export import build_example
from training.qwen_config import QwenConfig
from training.qwen_data import (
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
            model_inputs: dict[str, Any] = {
                "input_ids": inputs["input_ids"],
                "use_cache": False,
            }
            if inputs.get("attention_mask") is not None:
                model_inputs["attention_mask"] = inputs["attention_mask"]
            if inputs.get("position_ids") is not None:
                model_inputs["position_ids"] = inputs["position_ids"]
            outputs = base_causal.model(**model_inputs)
            hidden_states = outputs[0]
            shift_hidden = hidden_states[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            valid_mask = shift_labels != IGNORE_LABEL
            if valid_mask.any():
                logits = base_causal.lm_head(shift_hidden[valid_mask]).float()
                if num_items_in_batch is not None and num_items_in_batch != 0:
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


def _percentile(values: list[int], ratio: float) -> int:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * ratio)))
    return ordered[index]


def _token_length_stats(
    tokenized: dict[DatasetSplit, list[dict[str, list[int]]]],
) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    for split, rows in tokenized.items():
        totals = [len(row["input_ids"]) for row in rows]
        completions = [
            sum(1 for label in row["labels"] if label != IGNORE_LABEL) for row in rows
        ]
        stats[split.value] = {
            "count": len(rows),
            "min": min(totals),
            "p50": _percentile(totals, 0.5),
            "p95": _percentile(totals, 0.95),
            "max": max(totals),
            "completion_p50": _percentile(completions, 0.5),
            "completion_max": max(completions),
        }
    return stats


def _validate_accelerators(config: QwenConfig, torch: Any) -> None:
    """Fail fast before loading weights if optional GPU accelerators are incompatible."""
    if config.packing and config.attn_implementation != "flash_attention_2":
        raise ValueError(
            "PACKING_REQUIRES_FLASH_ATTN_2: pass --flash-attn together with --packing "
            "to isolate attention across packed samples"
        )
    if config.attn_implementation == "flash_attention_2":
        try:
            import_module("flash_attn")
        except (ImportError, KeyError) as error:
            raise ValueError(
                "FLASH_ATTN_NOT_INSTALLED: install flash-attn or omit --flash-attn"
            ) from error
        get_capability = getattr(torch.cuda, "get_device_capability", None)
        if callable(get_capability):
            major, minor = get_capability(0)
            if (major, minor) < (8, 0):
                raise ValueError(
                    f"FLASH_ATTN_REQUIRES_AMPERE_GPU: detected SM {major}.{minor} (< 8.0); "
                    "omit --flash-attn to use default sdpa"
                )
    if config.use_liger_kernel:
        if config.load_in_4bit:
            raise ValueError(
                "LIGER_KERNEL_REQUIRES_BF16_MODE: --liger-kernel is incompatible with "
                "4-bit QLoRA; use a BF16 config (load_in_4bit=false)"
            )
        try:
            import_module("liger_kernel")
        except (ImportError, KeyError) as error:
            raise ValueError(
                "LIGER_KERNEL_NOT_INSTALLED: install liger-kernel or omit --liger-kernel"
            ) from error


def pack_tokenized_examples(
    rows: list[dict[str, list[int]]], *, max_length: int
) -> list[dict[str, list[int]]]:
    """Pack variable-length examples into <= max_length bins with isolated position_ids."""
    bins: list[dict[str, list[int]]] = []
    # First-fit decreasing reduces wasted tail capacity while keeping deterministic order.
    for row in sorted(rows, key=lambda item: len(item["input_ids"]), reverse=True):
        ids = row["input_ids"]
        labels = list(row["labels"])
        if labels:
            # First token of each packed document must never be predicted from the previous doc.
            labels[0] = IGNORE_LABEL
        pos_ids = list(range(len(ids)))
        placed = False
        for bucket in bins:
            if len(bucket["input_ids"]) + len(ids) <= max_length:
                bucket["input_ids"].extend(ids)
                bucket["labels"].extend(labels)
                bucket["position_ids"].extend(pos_ids)
                placed = True
                break
        if not placed:
            bins.append(
                {
                    "input_ids": list(ids),
                    "labels": labels,
                    "position_ids": pos_ids,
                }
            )
    return bins


def _build_flattening_collator(torch: Any) -> Any:
    """Flatten a batch into a single padding-free [1, N] stream preserving -100 masks."""

    def collate(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        input_ids: list[int] = []
        labels: list[int] = []
        position_ids: list[int] = []
        for feature in features:
            ids = feature["input_ids"]
            feat_labels = list(feature["labels"])
            if feat_labels:
                feat_labels[0] = IGNORE_LABEL
            feat_pos = feature.get("position_ids")
            if feat_pos is None:
                feat_pos = list(range(len(ids)))
            input_ids.extend(ids)
            labels.extend(feat_labels)
            position_ids.extend(feat_pos)
        return {
            "input_ids": torch.tensor([input_ids], dtype=torch.long),
            "labels": torch.tensor([labels], dtype=torch.long),
            "position_ids": torch.tensor([position_ids], dtype=torch.long),
        }

    return collate


def _find_latest_checkpoint(checkpoints_dir: Path) -> Path:
    if not checkpoints_dir.is_dir():
        raise ValueError("NO_CHECKPOINT_TO_RESUME")
    candidates: list[tuple[int, Path]] = []
    for entry in checkpoints_dir.iterdir():
        if not entry.is_dir() or not entry.name.startswith("checkpoint-"):
            continue
        suffix = entry.name.removeprefix("checkpoint-")
        if suffix.isdigit():
            candidates.append((int(suffix), entry))
    if not candidates:
        raise ValueError("NO_CHECKPOINT_TO_RESUME")
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def train(
    directory: Path,
    output: Path,
    config: QwenConfig,
    *,
    resume: bool = False,
) -> dict[str, Any]:
    examples, dataset_meta = _load_training_splits(directory)
    resume_checkpoint: Path | None = None
    if resume:
        if (output / "manifest.json").exists():
            raise FileExistsError(output / "manifest.json")
        resume_checkpoint = _find_latest_checkpoint(output / "checkpoints")
    elif output.exists():
        raise FileExistsError(output)
    # Keep these packages out of server import/lifecycle and normal CI installs.
    torch = import_module("torch")
    transformers = import_module("transformers")
    datasets = import_module("datasets")
    peft = import_module("peft")
    trl = import_module("trl")
    if not torch.cuda.is_available():
        raise ValueError("QLORA_REQUIRES_CUDA")
    _validate_accelerators(config, torch)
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
    token_stats = _token_length_stats(tokenized)
    train_rows = (
        pack_tokenized_examples(
            tokenized[DatasetSplit.TRAIN], max_length=config.max_length
        )
        if config.packing
        else tokenized[DatasetSplit.TRAIN]
    )
    eval_rows = tokenized[DatasetSplit.VALIDATION]
    if config.packing:
        token_stats["train_packed_bins"] = {
            "count": len(train_rows),
            "min": min(len(row["input_ids"]) for row in train_rows),
            "max": max(len(row["input_ids"]) for row in train_rows),
        }
    print(
        f"Token stats (max_length={config.max_length}): {json.dumps(token_stats)}",
        flush=True,
    )
    output.mkdir(parents=True, exist_ok=resume)
    provenance = code_provenance()
    run = {
        "schema_version": 1,
        "config": config.model_dump(mode="json"),
        "dataset": dataset_meta,
        "token_stats": token_stats,
        "code": provenance,
        "request_hashes": {
            example["sample_id"]: example["request_hash"]
            for rows in examples.values()
            for example in rows
        },
        "chat_template_hash": canonical_hash(tokenizer.chat_template),
        "compute_dtype": str(dtype),
        "gpu": torch.cuda.get_device_name(0),
        "resumed_from": str(resume_checkpoint) if resume_checkpoint is not None else None,
    }
    if not (output / "run.json").exists():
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
            use_rslora=config.use_rslora,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(output / "checkpoints"),
        "max_length": None,
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "packing": False,
        "per_device_train_batch_size": config.batch_size,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "max_grad_norm": config.max_grad_norm,
        "lr_scheduler_type": config.lr_scheduler_type,
        "warmup_ratio": config.warmup_ratio,
        "optim": config.optim,
        "num_train_epochs": config.epochs,
        "group_by_length": False if config.packing else config.group_by_length,
        "dataloader_num_workers": config.dataloader_num_workers,
        "dataloader_pin_memory": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "bf16": dtype == torch.bfloat16,
        "fp16": dtype == torch.float16,
        "tf32": config.tf32 and dtype == torch.bfloat16,
        "eval_strategy": "steps" if config.eval_steps is not None else "epoch",
        "save_strategy": "steps" if config.eval_steps is not None else "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "save_total_limit": config.save_total_limit,
        "logging_steps": config.logging_steps,
        "seed": config.seed,
        "data_seed": config.seed,
        "report_to": "none",
        "push_to_hub": False,
    }
    if config.packing:
        # Keep position_ids intact when Trainer inspects dataset columns.
        sft_kwargs["remove_unused_columns"] = False
    if config.use_liger_kernel:
        sft_kwargs["use_liger_kernel"] = True
    if config.eval_steps is not None:
        sft_kwargs["eval_steps"] = config.eval_steps
        sft_kwargs["save_steps"] = config.eval_steps
    arguments = trl.SFTConfig(**sft_kwargs)
    if config.packing:
        data_collator: Any = _build_flattening_collator(torch)
    else:
        collator_kwargs: dict[str, Any] = {"label_pad_token_id": IGNORE_LABEL}
        if config.pad_to_multiple_of is not None:
            collator_kwargs["pad_to_multiple_of"] = config.pad_to_multiple_of
        data_collator = transformers.DataCollatorForSeq2Seq(
            tokenizer, **collator_kwargs
        )
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": arguments,
        "processing_class": tokenizer,
        "train_dataset": datasets.Dataset.from_list(train_rows),
        "eval_dataset": datasets.Dataset.from_list(eval_rows),
        "data_collator": data_collator,
    }
    if config.early_stopping_patience is not None:
        trainer_kwargs["callbacks"] = [
            transformers.EarlyStoppingCallback(
                early_stopping_patience=config.early_stopping_patience
            )
        ]
    trainer_cls = (
        trl.SFTTrainer
        if config.use_liger_kernel
        else _build_masked_loss_trainer(trl.SFTTrainer, torch)
    )
    trainer = trainer_cls(**trainer_kwargs)
    result = (
        trainer.train(resume_from_checkpoint=str(resume_checkpoint))
        if resume_checkpoint is not None
        else trainer.train()
    )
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
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run from the latest checkpoint under output/checkpoints",
    )
    parser.add_argument(
        "--flash-attn",
        action="store_true",
        help="Use FlashAttention-2 (requires flash-attn package and Ampere+ SM >= 8.0 GPU)",
    )
    parser.add_argument(
        "--packing",
        action="store_true",
        help="Pack examples up to max_length with isolated position_ids (requires --flash-attn)",
    )
    parser.add_argument(
        "--liger-kernel",
        action="store_true",
        help="Enable Liger Kernel fused ops (requires liger-kernel package and BF16 mode)",
    )
    args = parser.parse_args()
    try:
        config = QwenConfig.model_validate_json(args.config.read_bytes())
        overrides: dict[str, Any] = {}
        if args.flash_attn:
            overrides["attn_implementation"] = "flash_attention_2"
        if args.packing:
            overrides["packing"] = True
        if args.liger_kernel:
            overrides["use_liger_kernel"] = True
        if overrides:
            config = config.model_copy(update=overrides)
        train(args.directory, args.output, config, resume=args.resume)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"TRAINING_FAILED: {error}\n")
    print(
        f"Adapter saved to {args.output / 'adapter'}; no runtime promotion performed."
    )


if __name__ == "__main__":
    main()
