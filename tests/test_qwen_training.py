import json
from pathlib import Path

import pytest
from test_training_dataset import dataset, sample

from training.qwen_config import QwenConfig
from training.qwen_data import tokenize_example
from training.train import train


class Tokenizer:
    """Tiny deterministic template fake, not evidence of real Qwen tokenization."""

    chat_template = "fixture-template"

    def __init__(self):
        self.messages_seen = []

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, **kwargs
    ):
        self.messages_seen.append(messages)
        assert kwargs["enable_thinking"] is False
        text = "".join(
            f"<{message['role']}>{message.get('content', '')}{json.dumps(message['tool_calls']) if message.get('tool_calls') else ''}</end>"
            for message in messages
        )
        return text + "<assistant>" if add_generation_prompt else text

    def __call__(self, text, **kwargs):
        return {
            "input_ids": list(text.encode()),
            "attention_mask": [1] * len(text.encode()),
        }


def test_config_fixes_model_and_requires_immutable_revision():
    config = QwenConfig()
    assert config.model_id == "Qwen/Qwen3-8B"
    assert len(config.model_revision) == 40
    with pytest.raises(ValueError):
        QwenConfig(model_revision="main")
    with pytest.raises(ValueError):
        QwenConfig(model_id="other/model")


def test_only_final_completion_has_loss_and_schema_reaches_model():
    example = {
        "request": {
            "messages": [{"role": "user", "content": "RAM"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "Draft", "schema": {"type": "object"}},
            },
        },
        "target": {"role": "assistant", "content": "{}"},
    }
    row = tokenize_example(example, Tokenizer(), max_length=2048)
    assert len(row["labels"]) == len(row["input_ids"])
    supervised = bytes(token for token in row["labels"] if token != -100).decode()
    assert supervised == "{}</end>"
    prompt = bytes(
        token
        for token, label in zip(row["input_ids"], row["labels"], strict=True)
        if label == -100
    ).decode()
    assert '{"type": "object"}' in prompt and "RAM" in prompt


def test_requirement_training_prompt_uses_exact_runtime_qwen_projection():
    from ai_service.infrastructure.providers.qwen_protocol import prepare_qwen_request
    from training.dataset import load_dataset
    from training.export import build_example

    pilot = Path(__file__).parents[1] / "training" / "pilot-v1"
    loaded = load_dataset(pilot)
    sample = next(
        item for item in loaded.samples if item.task == "REQUIREMENT_EXTRACTION"
    )
    example = build_example(sample, loaded.snapshots[sample.snapshot_id])
    expected = prepare_qwen_request(example["request"])
    tokenizer = Tokenizer()

    tokenize_example(example, tokenizer, max_length=8192)

    assert tokenizer.messages_seen[0] == expected["messages"]
    schema = example["request"]["response_format"]["json_schema"]["schema"]
    assert (
        json.dumps(schema, ensure_ascii=False, sort_keys=True)
        in (expected["messages"][0]["content"])
    )


def test_overlong_examples_fail_instead_of_silently_truncating():
    example = {
        "request": {"messages": [{"role": "user", "content": "long"}]},
        "target": {"role": "assistant", "content": "{}"},
    }
    with pytest.raises(ValueError, match="TOO_LONG"):
        tokenize_example(example, Tokenizer(), max_length=1)


def test_unreviewed_dataset_fails_before_loading_gpu_libraries(tmp_path):
    source = dataset(tmp_path / "source", [sample()])
    with pytest.raises(ValueError, match="DATASET_REVIEW_REQUIRED"):
        train(source, tmp_path / "run", QwenConfig())
    assert not (tmp_path / "run").exists()


def test_checked_in_qwen_config_is_readable():
    path = Path(__file__).parents[1] / "training" / "qwen3-8b.json"
    assert QwenConfig.model_validate_json(path.read_bytes()).model_id == "Qwen/Qwen3-8B"
    bf16_path = Path(__file__).parents[1] / "training" / "qwen3-8b-a100-bf16.json"
    bf16_cfg = QwenConfig.model_validate_json(bf16_path.read_bytes())
    assert bf16_cfg.load_in_4bit is False
    assert bf16_cfg.optim == "adamw_torch_fused"
    assert bf16_cfg.batch_size == 2
    assert bf16_cfg.gradient_accumulation_steps == 8
    assert bf16_cfg.group_by_length is True
    assert bf16_cfg.tf32 is True
    assert bf16_cfg.weight_decay == 0.01
    assert bf16_cfg.eval_steps == 50
    assert bf16_cfg.early_stopping_patience == 3


def test_completed_tool_history_is_context_not_training_target():
    example = {
        "request": {
            "messages": [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "prior-tool-call"},
                {"role": "tool", "content": "prior-result"},
            ]
        },
        "target": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "search_web", "arguments": '{"query":"GPU"}'}}
            ],
        },
    }
    row = tokenize_example(example, Tokenizer(), max_length=2048)
    supervised = bytes(token for token in row["labels"] if token != -100).decode()
    assert "search_web" in supervised
    assert "prior-tool-call" not in supervised and "prior-result" not in supervised


def test_recipe_builds_nf4_adapter_and_artifacts_without_real_gpu(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace as NS

    import training.train as module

    samples = [
        sample(
            sample_id=f"s-{split}",
            scenario_id=f"family-{split}",
            split=split,
            review_status="APPROVED",
            reviewed_by="fixture",
        )
        for split in ("train", "validation", "test")
    ]
    source = dataset(tmp_path / "source", samples)
    observed = {}

    def options(name):
        def capture(*args, **kwargs):
            observed[name] = kwargs
            return NS(**kwargs)

        return capture

    class SavedTokenizer(Tokenizer):
        def save_pretrained(self, path):
            (path / "tokenizer_config.json").write_text("{}")

    class Trainer:
        def __init__(self, **kwargs):
            observed["trainer"] = kwargs

        def train(self):
            return NS(metrics={"train_loss": 0.4})

        def save_model(self, path):
            target = Path(path)
            target.mkdir()
            (target / "adapter_config.json").write_text("{}")
            (target / "adapter_model.safetensors").write_text("fixture-not-weights")

    model = NS(config=NS(use_cache=True))
    modules = {
        "torch": NS(
            cuda=NS(
                is_available=lambda: True,
                is_bf16_supported=lambda: True,
                get_device_name=lambda device: "fixture-GPU",
            ),
            bfloat16="bf16",
            float16="fp16",
        ),
        "transformers": NS(
            set_seed=lambda seed: None,
            AutoTokenizer=NS(from_pretrained=lambda *a, **kw: SavedTokenizer()),
            AutoModelForCausalLM=NS(from_pretrained=lambda *a, **kw: model),
            BitsAndBytesConfig=options("quantization"),
            DataCollatorForSeq2Seq=options("collator"),
        ),
        "datasets": NS(Dataset=NS(from_list=lambda rows: rows)),
        "peft": NS(
            prepare_model_for_kbit_training=lambda model, **kw: model,
            get_peft_model=lambda model, config: model,
            LoraConfig=options("lora"),
        ),
        "trl": NS(SFTConfig=options("sft"), SFTTrainer=Trainer),
    }
    seen = []

    def tokenized(example, tokenizer, **kwargs):
        seen.append(example["sample_id"])
        return {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]}

    monkeypatch.setattr(module, "import_module", modules.__getitem__)
    monkeypatch.setattr(module, "tokenize_example", tokenized)
    output = tmp_path / "trained"
    result = module.train(source, output, QwenConfig())
    assert seen == ["s-train", "s-validation"]
    assert observed["quantization"]["bnb_4bit_quant_type"] == "nf4"
    assert observed["lora"]["target_modules"] == "all-linear"
    assert observed["sft"]["dataset_kwargs"] == {"skip_prepare_dataset": True}
    assert observed["sft"]["max_length"] is None
    assert observed["trainer"]["train_dataset"][0]["labels"] == [-100, 2]
    assert result["adapter_files"]["adapter_model.safetensors"]
    assert json.loads((output / "manifest.json").read_text())["compute_dtype"] == "bf16"
    assert observed["sft"]["optim"] == "paged_adamw_8bit"
    assert observed["sft"]["lr_scheduler_type"] == "cosine"
    assert observed["collator"]["pad_to_multiple_of"] == 8


def test_train_accepts_preexported_sft_jsonl_directory_and_normalizes_peft_prefixes(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace as NS

    import training.train as module
    from training.qwen_data import load_sft_jsonl_splits

    sft_dir = tmp_path / "merged_sft"
    sft_dir.mkdir()
    train_row = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Build PC 25 trieu"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "propose_requirements",
                            "arguments": '{"items":[]}',
                        }
                    }
                ],
            },
        ],
        "tools": [{"type": "function", "function": {"name": "propose_requirements"}}],
    }
    val_row = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Chao ban"},
            {"role": "assistant", "content": "Chao ban!"},
        ],
        "tools": [],
    }
    (sft_dir / "train.jsonl").write_text(json.dumps(train_row) + "\n")
    (sft_dir / "val.jsonl").write_text(json.dumps(val_row) + "\n")

    splits, _ = load_sft_jsonl_splits(sft_dir)
    assert len(splits["train"]) == 1 and len(splits["validation"]) == 1
    tok_row = tokenize_example(splits["train"][0], Tokenizer(), max_length=2048)
    supervised = bytes(t for t in tok_row["labels"] if t != -100).decode()
    assert "propose_requirements" in supervised
    assert "Build PC 25 trieu" not in supervised

    saved_tensors: dict[str, dict[str, str]] = {}

    class SavedTokenizer(Tokenizer):
        pad_token = None
        eos_token = "<eos>"

        def save_pretrained(self, path):
            (path / "tokenizer_config.json").write_text("{}")

    class FakeTrainer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def train(self):
            return NS(metrics={"train_loss": 0.2})

        def save_model(self, path):
            target = Path(path)
            target.mkdir()
            (target / "adapter_config.json").write_text("{}")
            (target / "adapter_model.safetensors").write_text("stub")

    def fake_load_file(path):
        return {
            "base_model.model.base_model.model.layers.0.lora_A.weight": "w1",
            "base_model.model.layers.1.lora_B.weight": "w2",
        }

    def fake_save_file(tensors, path):
        saved_tensors[path] = tensors

    model = NS(config=NS(use_cache=True))
    modules = {
        "torch": NS(
            cuda=NS(
                is_available=lambda: True,
                is_bf16_supported=lambda: True,
                get_device_name=lambda device: "A100",
            ),
            bfloat16="bf16",
            float16="fp16",
        ),
        "transformers": NS(
            set_seed=lambda seed: None,
            AutoTokenizer=NS(from_pretrained=lambda *a, **kw: SavedTokenizer()),
            AutoModelForCausalLM=NS(from_pretrained=lambda *a, **kw: model),
            BitsAndBytesConfig=lambda **kw: NS(**kw),
            DataCollatorForSeq2Seq=lambda *a, **kw: NS(**kw),
        ),
        "datasets": NS(Dataset=NS(from_list=lambda rows: rows)),
        "peft": NS(
            prepare_model_for_kbit_training=lambda model, **kw: model,
            get_peft_model=lambda model, config: model,
            LoraConfig=lambda **kw: NS(**kw),
        ),
        "trl": NS(SFTConfig=lambda **kw: NS(**kw), SFTTrainer=FakeTrainer),
        "safetensors.torch": NS(load_file=fake_load_file, save_file=fake_save_file),
    }
    monkeypatch.setattr(module, "import_module", modules.__getitem__)
    output = tmp_path / "out"
    manifest = module.train(sft_dir, output, QwenConfig())
    assert manifest["dataset"]["source_format"] == "sft_jsonl"
    assert manifest["dataset"]["counts"] == {"train": 1, "validation": 1}
    assert manifest["normalized_peft_prefix_keys"] == 1
    adapter_file = str(output / "adapter" / "adapter_model.safetensors")
    assert set(saved_tensors[adapter_file]) == {
        "base_model.model.layers.0.lora_A.weight",
        "base_model.model.layers.1.lora_B.weight",
    }

    bad_dir = tmp_path / "bad_sft"
    bad_dir.mkdir()
    (bad_dir / "train.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "no assistant"}]}) + "\n"
    )
    (bad_dir / "val.jsonl").write_text(json.dumps(val_row) + "\n")
    with pytest.raises(ValueError, match="INVALID_SFT_JSONL_ROW"):
        load_sft_jsonl_splits(bad_dir)


def test_bf16_lora_mode_skips_4bit_quantization_and_enables_input_grads(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace as NS

    import training.train as module

    sft_dir = tmp_path / "sft"
    sft_dir.mkdir()
    row = {
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
    }
    (sft_dir / "train.jsonl").write_text(json.dumps(row) + "\n")
    (sft_dir / "val.jsonl").write_text(json.dumps(row) + "\n")

    called = {"kbit": False, "input_grads": False, "model_kwargs": None}

    class SavedTokenizer(Tokenizer):
        def save_pretrained(self, path):
            (path / "tokenizer_config.json").write_text("{}")

    class FakeTrainer:
        def __init__(self, **kwargs):
            pass

        def train(self):
            return NS(metrics={"train_loss": 0.1})

        def save_model(self, path):
            target = Path(path)
            target.mkdir()
            (target / "adapter_config.json").write_text("{}")

    def fake_from_pretrained(model_id, **kwargs):
        called["model_kwargs"] = kwargs
        return NS(
            config=NS(use_cache=True),
            enable_input_require_grads=lambda: called.__setitem__("input_grads", True),
        )

    modules = {
        "torch": NS(
            cuda=NS(
                is_available=lambda: True,
                is_bf16_supported=lambda: True,
                get_device_name=lambda device: "A100-80GB",
                get_device_capability=lambda device: (8, 0),
            ),
            bfloat16="bf16",
            float16="fp16",
        ),
        "flash_attn": NS(),
        "transformers": NS(
            set_seed=lambda seed: None,
            AutoTokenizer=NS(from_pretrained=lambda *a, **kw: SavedTokenizer()),
            AutoModelForCausalLM=NS(from_pretrained=fake_from_pretrained),
            BitsAndBytesConfig=lambda **kw: (_ for _ in ()).throw(
                AssertionError("BitsAndBytesConfig must not be used in BF16 mode")
            ),
            DataCollatorForSeq2Seq=lambda *a, **kw: NS(**kw),
        ),
        "datasets": NS(Dataset=NS(from_list=lambda rows: rows)),
        "peft": NS(
            prepare_model_for_kbit_training=lambda model, **kw: called.__setitem__(
                "kbit", True
            ),
            get_peft_model=lambda model, config: model,
            LoraConfig=lambda **kw: NS(**kw),
        ),
        "trl": NS(SFTConfig=lambda **kw: NS(**kw), SFTTrainer=FakeTrainer),
    }
    monkeypatch.setattr(module, "import_module", modules.__getitem__)
    cfg = QwenConfig(
        load_in_4bit=False,
        optim="adamw_torch_fused",
        attn_implementation="flash_attention_2",
    )
    manifest = module.train(sft_dir, tmp_path / "bf16_out", cfg)
    assert called["kbit"] is False
    assert called["input_grads"] is True
    assert "quantization_config" not in called["model_kwargs"]
    assert called["model_kwargs"]["attn_implementation"] == "flash_attention_2"
    assert manifest["config"]["load_in_4bit"] is False


def test_publish_normalizes_and_uploads_adapter_or_merged_bf16_to_hf(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace as NS

    import training.publish as pub
    import training.train as train_mod
    from training.serve import serving_command

    adapter_dir = tmp_path / "final_adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"r": 16}')
    (adapter_dir / "adapter_model.safetensors").write_text("stub")
    (adapter_dir / "tokenizer_config.json").write_text("{}")

    fixed_calls: list[dict[str, str]] = []
    hf_calls: dict[str, object] = {}

    class FakeHfApi:
        def __init__(self, token):
            hf_calls["token"] = token

        def create_repo(self, **kwargs):
            hf_calls["create_repo"] = kwargs

        def upload_folder(self, **kwargs):
            hf_calls["upload_folder"] = kwargs
            hf_calls["uploaded_files"] = sorted(
                p.name for p in Path(kwargs["folder_path"]).iterdir() if p.is_file()
            )
            return NS(commit_url="https://huggingface.co/org/repo/commit/abc")

        def create_tag(self, **kwargs):
            hf_calls["create_tag"] = kwargs

    fake_st = NS(
        load_file=lambda p: {
            "base_model.model.base_model.model.layers.0.lora_A.weight": "w"
        },
        save_file=lambda tensors, p: fixed_calls.append(tensors),
    )

    monkeypatch.setattr(train_mod, "import_module", lambda name: fake_st)

    # 1. Dry-run needs no HF_TOKEN and normalizes in staging copy.
    monkeypatch.delenv("HF_TOKEN", raising=False)
    dry = pub.publish_artifact(
        adapter_dir, QwenConfig(), repo_id="gearpc/qwen3-8b-lora", execute=False
    )
    assert dry["executed"] is False
    assert dry["mode"] == "adapter"
    assert dry["normalized_peft_prefix_keys"] == 1
    assert "manifest.json" in dry["files"]
    assert fixed_calls and "base_model.model.layers.0.lora_A.weight" in fixed_calls[0]

    # 2. Execute without HF_TOKEN fails cleanly.
    with pytest.raises(ValueError, match="MISSING_HF_TOKEN"):
        pub.publish_artifact(
            adapter_dir, QwenConfig(), repo_id="gearpc/qwen3-8b-lora", execute=True
        )

    # 3. Execute adapter upload to private HF repo with tag.
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret")
    monkeypatch.setattr(
        pub,
        "import_module",
        lambda name: NS(HfApi=FakeHfApi) if name == "huggingface_hub" else fake_st,
    )
    res = pub.publish_artifact(
        adapter_dir,
        QwenConfig(),
        repo_id="gearpc/qwen3-8b-lora",
        revision_tag="v1.0.0",
        execute=True,
    )
    assert res["executed"] is True
    assert res["commit_url"] == "https://huggingface.co/org/repo/commit/abc"
    assert hf_calls["create_repo"]["private"] is True
    assert hf_calls["create_tag"]["tag"] == "v1.0.0"
    assert "adapter_model.safetensors" in hf_calls["uploaded_files"]

    # 4. Execute --merge loads base in pure BF16 (no 4-bit), merges, and uploads.
    merge_obs: dict[str, object] = {}

    class MergedModel:
        def save_pretrained(self, path, *, safe_serialization):
            merge_obs["safe_serialization"] = safe_serialization
            (Path(path) / "model.safetensors").write_text("merged")

    class FakePeft:
        @staticmethod
        def from_pretrained(base, path):
            merge_obs["attached_adapter"] = path
            return NS(merge_and_unload=lambda: MergedModel())

    class FakeTok:
        def save_pretrained(self, path):
            (Path(path) / "tokenizer_config.json").write_text("{}")

    def fake_base_load(model_id, **kwargs):
        merge_obs["base_kwargs"] = kwargs
        return NS()

    merge_modules = {
        "torch": NS(bfloat16="bf16"),
        "transformers": NS(
            AutoTokenizer=NS(from_pretrained=lambda *a, **kw: FakeTok()),
            AutoModelForCausalLM=NS(from_pretrained=fake_base_load),
        ),
        "peft": NS(PeftModel=FakePeft),
        "huggingface_hub": NS(HfApi=FakeHfApi),
    }
    monkeypatch.setattr(pub, "import_module", merge_modules.__getitem__)
    merged_local = tmp_path / "merged_local"
    merged_res = pub.publish_artifact(
        adapter_dir,
        QwenConfig(),
        repo_id="gearpc/qwen3-8b-merged",
        merge=True,
        merged_output=merged_local,
        execute=True,
    )
    assert merged_res["mode"] == "merged-bf16"
    assert merge_obs["base_kwargs"]["dtype"] == "bf16"
    assert "quantization_config" not in merge_obs["base_kwargs"]
    assert merge_obs["safe_serialization"] is True
    assert (merged_local / "model.safetensors").is_file()
    assert (merged_local / "publish_manifest.json").is_file()

    # 5. serve.py supports --adapter-repo and --merged-repo directly from HF.
    cmd_lora = serving_command(QwenConfig(), adapter_repo="gearpc/qwen3-8b-lora")
    assert "--enable-lora" in cmd_lora
    assert "gearpc-qwen3-8b=gearpc/qwen3-8b-lora" in cmd_lora

    cmd_merged = serving_command(QwenConfig(), merged_repo="gearpc/qwen3-8b-merged")
    assert cmd_merged[:3] == ["vllm", "serve", "gearpc/qwen3-8b-merged"]
    assert "--enable-lora" not in cmd_merged
    assert "--enable-prefix-caching" in cmd_merged

    cmd_no_apc = serving_command(QwenConfig(), enable_prefix_caching=False)
    assert "--enable-prefix-caching" not in cmd_no_apc


def test_train_optimizations_step_eval_early_stopping_token_stats_and_resume(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace as NS

    import training.train as module

    sft_dir = tmp_path / "sft"
    sft_dir.mkdir()
    row_short = {
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]
    }
    row_long = {
        "messages": [
            {"role": "user", "content": "Tu van PC gaming 1440p ngan sach 25 trieu"},
            {"role": "assistant", "content": "Toi de xuat cau hinh RTX 4070 + i5-14600K."},
        ]
    }
    (sft_dir / "train.jsonl").write_text(
        json.dumps(row_short) + "\n" + json.dumps(row_long) + "\n"
    )
    (sft_dir / "val.jsonl").write_text(json.dumps(row_short) + "\n")

    observed: dict[str, object] = {}

    class SavedTokenizer(Tokenizer):
        def save_pretrained(self, path):
            (path / "tokenizer_config.json").write_text("{}")

    class FakeTrainer:
        def __init__(self, **kwargs):
            observed["trainer_kwargs"] = kwargs

        def train(self, *, resume_from_checkpoint=None):
            observed["resume_from_checkpoint"] = resume_from_checkpoint
            return NS(metrics={"train_loss": 0.12})

        def save_model(self, path):
            target = Path(path)
            target.mkdir(exist_ok=True)
            (target / "adapter_config.json").write_text("{}")
            (target / "adapter_model.safetensors").write_text("stub")

    model = NS(config=NS(use_cache=True), enable_input_require_grads=lambda: None)

    def capture(name):
        def _fn(*args, **kwargs):
            observed[name] = kwargs
            return NS(**kwargs)

        return _fn

    modules = {
        "torch": NS(
            cuda=NS(
                is_available=lambda: True,
                is_bf16_supported=lambda: True,
                get_device_name=lambda device: "A100-80GB",
                get_device_capability=lambda device: (8, 0),
            ),
            bfloat16="bf16",
            float16="fp16",
        ),
        "flash_attn": NS(),
        "transformers": NS(
            set_seed=lambda seed: None,
            AutoTokenizer=NS(from_pretrained=lambda *a, **kw: SavedTokenizer()),
            AutoModelForCausalLM=NS(from_pretrained=lambda *a, **kw: model),
            BitsAndBytesConfig=capture("quantization"),
            DataCollatorForSeq2Seq=capture("collator"),
            EarlyStoppingCallback=capture("early_stopping"),
        ),
        "datasets": NS(Dataset=NS(from_list=lambda rows: rows)),
        "peft": NS(
            prepare_model_for_kbit_training=lambda m, **kw: m,
            get_peft_model=lambda m, cfg: m,
            LoraConfig=capture("lora"),
        ),
        "trl": NS(SFTConfig=capture("sft"), SFTTrainer=FakeTrainer),
    }
    monkeypatch.setattr(module, "import_module", modules.__getitem__)

    cfg = QwenConfig(
        load_in_4bit=False,
        optim="adamw_torch_fused",
        batch_size=2,
        gradient_accumulation_steps=8,
        weight_decay=0.02,
        max_grad_norm=0.5,
        group_by_length=True,
        tf32=True,
        dataloader_num_workers=4,
        logging_steps=10,
        eval_steps=50,
        save_total_limit=4,
        early_stopping_patience=3,
        use_rslora=True,
    )

    # Resume fails cleanly when no checkpoints exist.
    empty_out = tmp_path / "empty_resume"
    empty_out.mkdir()
    with pytest.raises(ValueError, match="NO_CHECKPOINT_TO_RESUME"):
        module.train(sft_dir, empty_out, cfg, resume=True)

    # Resume picks highest-step checkpoint-* and wires all optimized SFT/LoRA kwargs.
    resumed_out = tmp_path / "resumed_run"
    (resumed_out / "checkpoints" / "checkpoint-50").mkdir(parents=True)
    (resumed_out / "checkpoints" / "checkpoint-150").mkdir(parents=True)
    (resumed_out / "checkpoints" / "checkpoint-100").mkdir(parents=True)

    manifest = module.train(sft_dir, resumed_out, cfg, resume=True)
    assert observed["resume_from_checkpoint"] == str(
        resumed_out / "checkpoints" / "checkpoint-150"
    )
    assert observed["lora"]["use_rslora"] is True
    assert observed["sft"]["weight_decay"] == 0.02
    assert observed["sft"]["max_grad_norm"] == 0.5
    assert observed["sft"]["group_by_length"] is True
    assert observed["sft"]["tf32"] is True
    assert observed["sft"]["dataloader_num_workers"] == 4
    assert observed["sft"]["logging_steps"] == 10
    assert observed["sft"]["eval_strategy"] == "steps"
    assert observed["sft"]["save_strategy"] == "steps"
    assert observed["sft"]["eval_steps"] == 50
    assert observed["sft"]["save_steps"] == 50
    assert observed["sft"]["save_total_limit"] == 4
    assert observed["early_stopping"]["early_stopping_patience"] == 3
    assert len(observed["trainer_kwargs"]["callbacks"]) == 1
    assert manifest["token_stats"]["train"]["count"] == 2
    assert (
        manifest["token_stats"]["train"]["max"] > manifest["token_stats"]["train"]["min"]
    )
    assert manifest["resumed_from"] == str(
        resumed_out / "checkpoints" / "checkpoint-150"
    )

    # Completed run with manifest.json refuses resume so finished artifacts aren't overwritten.
    with pytest.raises(FileExistsError):
        module.train(sft_dir, resumed_out, cfg, resume=True)


def test_optional_accelerators_fail_fast_on_incompatibilities_and_pack_safely(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace as NS

    import training.train as module

    sft_dir = tmp_path / "sft"
    sft_dir.mkdir()
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"Prompt {i}"},
                {"role": "assistant", "content": f"Reply {i}"},
            ]
        }
        for i in range(3)
    ]
    (sft_dir / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (sft_dir / "val.jsonl").write_text(json.dumps(rows[0]) + "\n")

    def base_modules(*, capability=(8, 0), with_flash=True, with_liger=True):
        observed: dict[str, object] = {}

        class SavedTokenizer(Tokenizer):
            def save_pretrained(self, path):
                (path / "tokenizer_config.json").write_text("{}")

        class FakeTrainer:
            def __init__(self, **kwargs):
                observed["trainer_cls"] = type(self)
                observed["trainer_kwargs"] = kwargs

            def train(self):
                return NS(metrics={"train_loss": 0.1})

            def save_model(self, path):
                target = Path(path)
                target.mkdir(exist_ok=True)
                (target / "adapter_config.json").write_text("{}")
                (target / "adapter_model.safetensors").write_text("stub")

        def capture(name):
            def _fn(*args, **kwargs):
                observed[name] = kwargs
                return NS(**kwargs)

            return _fn

        mods = {
            "torch": NS(
                cuda=NS(
                    is_available=lambda: True,
                    is_bf16_supported=lambda: True,
                    get_device_name=lambda device: "A100",
                    get_device_capability=lambda device: capability,
                ),
                bfloat16="bf16",
                float16="fp16",
                long="int64",
                tensor=lambda data, dtype=None: {"data": data, "dtype": dtype},
            ),
            "transformers": NS(
                set_seed=lambda seed: None,
                AutoTokenizer=NS(from_pretrained=lambda *a, **kw: SavedTokenizer()),
                AutoModelForCausalLM=NS(
                    from_pretrained=lambda *a, **kw: NS(
                        config=NS(use_cache=True),
                        enable_input_require_grads=lambda: None,
                    )
                ),
                BitsAndBytesConfig=capture("quantization"),
                DataCollatorForSeq2Seq=capture("collator"),
            ),
            "datasets": NS(Dataset=NS(from_list=lambda data: data)),
            "peft": NS(
                prepare_model_for_kbit_training=lambda m, **kw: m,
                get_peft_model=lambda m, cfg: m,
                LoraConfig=capture("lora"),
            ),
            "trl": NS(SFTConfig=capture("sft"), SFTTrainer=FakeTrainer),
        }
        if with_flash:
            mods["flash_attn"] = NS()
        if with_liger:
            mods["liger_kernel"] = NS()
        return mods, observed, FakeTrainer

    # 1. Packing without flash_attention_2 fails before loading model.
    mods, _, _ = base_modules()
    monkeypatch.setattr(module, "import_module", mods.__getitem__)
    with pytest.raises(ValueError, match="PACKING_REQUIRES_FLASH_ATTN_2"):
        module.train(
            sft_dir,
            tmp_path / "fail_pack",
            QwenConfig(load_in_4bit=False, packing=True, attn_implementation="sdpa"),
        )

    # 2. FlashAttention-2 missing package fails fast.
    mods, _, _ = base_modules(with_flash=False)
    monkeypatch.setattr(module, "import_module", mods.__getitem__)
    with pytest.raises(ValueError, match="FLASH_ATTN_NOT_INSTALLED"):
        module.train(
            sft_dir,
            tmp_path / "fail_fa_pkg",
            QwenConfig(load_in_4bit=False, attn_implementation="flash_attention_2"),
        )

    # 3. FlashAttention-2 on pre-Ampere GPU (e.g. T4 SM 7.5) fails fast.
    mods, _, _ = base_modules(capability=(7, 5), with_flash=True)
    monkeypatch.setattr(module, "import_module", mods.__getitem__)
    with pytest.raises(ValueError, match="FLASH_ATTN_REQUIRES_AMPERE_GPU"):
        module.train(
            sft_dir,
            tmp_path / "fail_fa_sm",
            QwenConfig(load_in_4bit=False, attn_implementation="flash_attention_2"),
        )

    # 4. Liger Kernel with 4-bit QLoRA fails fast.
    mods, _, _ = base_modules(with_liger=True)
    monkeypatch.setattr(module, "import_module", mods.__getitem__)
    with pytest.raises(ValueError, match="LIGER_KERNEL_REQUIRES_BF16_MODE"):
        module.train(
            sft_dir,
            tmp_path / "fail_liger_4bit",
            QwenConfig(load_in_4bit=True, use_liger_kernel=True),
        )

    # 5. Liger Kernel missing package fails fast.
    mods, _, _ = base_modules(with_liger=False)
    monkeypatch.setattr(module, "import_module", mods.__getitem__)
    with pytest.raises(ValueError, match="LIGER_KERNEL_NOT_INSTALLED"):
        module.train(
            sft_dir,
            tmp_path / "fail_liger_pkg",
            QwenConfig(load_in_4bit=False, use_liger_kernel=True),
        )

    # 6. Packing isolates position_ids & preserves -100 masks without leaking across docs.
    packed = module.pack_tokenized_examples(
        [
            {"input_ids": [1, 2, 3], "labels": [-100, -100, 3]},
            {"input_ids": [4, 5], "labels": [4, 5]},
            {"input_ids": [6, 7, 8, 9], "labels": [-100, -100, 8, 9]},
        ],
        max_length=6,
    )
    assert len(packed) == 2
    # Bin 0 packs [6,7,8,9] (len 4) + [4,5] (len 2); boundary label at index 4 forced to -100.
    assert packed[0]["input_ids"] == [6, 7, 8, 9, 4, 5]
    assert packed[0]["position_ids"] == [0, 1, 2, 3, 0, 1]
    assert packed[0]["labels"] == [-100, -100, 8, 9, -100, 5]
    assert packed[1]["input_ids"] == [1, 2, 3]
    assert packed[1]["position_ids"] == [0, 1, 2]

    # 7. Happy path: BF16 + flash_attention_2 + packing + liger_kernel.
    mods, observed, fake_trainer_cls = base_modules()
    monkeypatch.setattr(module, "import_module", mods.__getitem__)
    manifest = module.train(
        sft_dir,
        tmp_path / "ok_accel",
        QwenConfig(
            load_in_4bit=False,
            attn_implementation="flash_attention_2",
            packing=True,
            use_liger_kernel=True,
        ),
    )
    assert observed["sft"]["group_by_length"] is False
    assert observed["sft"]["remove_unused_columns"] is False
    assert observed["sft"]["use_liger_kernel"] is True
    assert observed["trainer_cls"] is fake_trainer_cls
    assert manifest["token_stats"]["train_packed_bins"]["count"] == 1
    collated = observed["trainer_kwargs"]["data_collator"](
        observed["trainer_kwargs"]["train_dataset"]
    )
    assert collated["position_ids"]["data"][0].count(0) == 3
