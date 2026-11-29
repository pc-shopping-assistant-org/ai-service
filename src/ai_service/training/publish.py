"""Normalize, optionally merge to BF16, and upload a verified Qwen artifact to Hugging Face.

Dry-run by default: only --execute creates/uploads to Hugging Face using HF_TOKEN.
"""

import argparse
import json
import os
import re
import shutil
import tempfile
from importlib import import_module
from pathlib import Path
from typing import Any

from ai_service.training.artifacts import adapter_manifest, file_hash, write_json
from ai_service.training.qwen_config import QwenConfig
from ai_service.training.train import normalize_peft_safetensors_prefixes

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _validate_repo_id(repo_id: str) -> str:
    if not _HF_REPO_RE.fullmatch(repo_id):
        raise ValueError(f"INVALID_HF_REPO_ID: {repo_id!r}")
    return repo_id


def _resolve_adapter_source(
    artifact_dir: Path, config: QwenConfig
) -> tuple[Path, dict[str, Any]]:
    if (artifact_dir / "manifest.json").is_file():
        manifest = adapter_manifest(artifact_dir, config)
        return artifact_dir / "adapter", manifest
    if (artifact_dir / "adapter_config.json").is_file() and (
        artifact_dir / "adapter_model.safetensors"
    ).is_file():
        files = {
            path.name: file_hash(path)
            for path in sorted(artifact_dir.iterdir())
            if path.is_file()
        }
        return artifact_dir, {
            "schema_version": 1,
            "config": config.model_dump(mode="json"),
            "adapter_files": files,
            "source_format": "standalone_adapter",
        }
    raise ValueError("ADAPTER_ARTIFACT_INCOMPLETE")


def _stage_normalized_adapter(
    source_adapter: Path,
    manifest: dict[str, Any],
    stage_dir: Path,
) -> tuple[int, dict[str, Any]]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(source_adapter.iterdir()):
        if item.is_file():
            shutil.copy2(item, stage_dir / item.name)
    fixed_keys = normalize_peft_safetensors_prefixes(stage_dir)
    updated_files = {
        path.name: file_hash(path)
        for path in sorted(stage_dir.iterdir())
        if path.is_file() and path.name != "manifest.json"
    }
    updated_manifest = {
        **manifest,
        "adapter_files": updated_files,
        "normalized_peft_prefix_keys": fixed_keys,
    }
    write_json(stage_dir / "manifest.json", updated_manifest)
    return fixed_keys, updated_manifest


def _merge_adapter_to_bf16(
    adapter_dir: Path,
    merge_dir: Path,
    config: QwenConfig,
    manifest: dict[str, Any],
) -> None:
    torch = import_module("torch")
    transformers = import_module("transformers")
    peft = import_module("peft")

    merge_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(adapter_dir)
        if (adapter_dir / "tokenizer_config.json").is_file()
        else config.model_id,
        revision=None
        if (adapter_dir / "tokenizer_config.json").is_file()
        else config.model_revision,
    )
    base_model = transformers.AutoModelForCausalLM.from_pretrained(
        config.model_id,
        revision=config.model_revision,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    peft_model = peft.PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merge_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merge_dir))
    merged_files = {
        path.name: file_hash(path)
        for path in sorted(merge_dir.iterdir())
        if path.is_file() and path.name != "publish_manifest.json"
    }
    write_json(
        merge_dir / "publish_manifest.json",
        {
            **manifest,
            "publish_mode": "merged-bf16",
            "merged_files": merged_files,
        },
    )


def publish_artifact(
    artifact_dir: Path,
    config: QwenConfig,
    *,
    repo_id: str,
    merge: bool = False,
    private: bool = True,
    revision_tag: str | None = None,
    commit_message: str | None = None,
    token_env: str = "HF_TOKEN",
    merged_output: Path | None = None,
    execute: bool = False,
) -> dict[str, Any]:
    _validate_repo_id(repo_id)
    if revision_tag is not None and not _TAG_RE.fullmatch(revision_tag):
        raise ValueError(f"INVALID_REVISION_TAG: {revision_tag!r}")
    if merged_output is not None and not merge:
        raise ValueError("MERGED_OUTPUT_REQUIRES_MERGE")
    if merged_output is not None and merged_output.exists():
        raise FileExistsError(merged_output)

    source_adapter, manifest = _resolve_adapter_source(artifact_dir, config)
    mode = "merged-bf16" if merge else "adapter"

    with tempfile.TemporaryDirectory(prefix="gearpc-hf-publish-") as tmp:
        tmp_root = Path(tmp)
        staged_adapter = tmp_root / "adapter"
        fixed_keys, updated_manifest = _stage_normalized_adapter(
            source_adapter, manifest, staged_adapter
        )
        upload_dir = staged_adapter
        if merge:
            target_merge = merged_output if merged_output is not None else tmp_root / "merged"
            if execute or merged_output is not None:
                _merge_adapter_to_bf16(staged_adapter, target_merge, config, updated_manifest)
                upload_dir = target_merge

        files = (
            sorted(path.name for path in upload_dir.iterdir() if path.is_file())
            if upload_dir.is_dir()
            else []
        )
        message = (
            commit_message
            or f"Publish {mode} for {config.model_id}@{config.model_revision[:8]}"
        )
        summary: dict[str, Any] = {
            "executed": execute,
            "mode": mode,
            "repo_id": repo_id,
            "private": private,
            "revision_tag": revision_tag,
            "commit_message": message,
            "normalized_peft_prefix_keys": fixed_keys,
            "files": files,
            "merged_output": str(merged_output) if merged_output is not None else None,
        }
        if not execute:
            return summary

        token = os.environ.get(token_env, "").strip()
        if not token:
            raise ValueError(f"MISSING_HF_TOKEN: set environment variable {token_env}")
        hf = import_module("huggingface_hub")
        api = hf.HfApi(token=token)
        api.create_repo(
            repo_id=repo_id,
            repo_type="model",
            private=private,
            exist_ok=True,
        )
        commit_info = api.upload_folder(
            repo_id=repo_id,
            folder_path=str(upload_dir),
            repo_type="model",
            commit_message=message,
        )
        if revision_tag is not None:
            api.create_tag(
                repo_id=repo_id,
                tag=revision_tag,
                repo_type="model",
                exist_ok=True,
            )
        summary["commit_url"] = getattr(commit_info, "commit_url", None)
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path, help="Training output dir or standalone adapter dir")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--repo-id", required=True, help="Target Hugging Face repo (owner/name)")
    parser.add_argument("--merge", action="store_true", help="Merge LoRA into BF16 base weights before upload")
    parser.add_argument("--merged-output", type=Path, help="Optional local directory to keep merged BF16 model")
    parser.add_argument("--public", action="store_true", help="Create public HF repo (default: private)")
    parser.add_argument("--revision-tag", help="Optional git tag to create on HF repo after upload")
    parser.add_argument("--commit-message", help="Custom Hugging Face commit message")
    parser.add_argument("--token-env", default="HF_TOKEN", help="Env var holding HF write token")
    parser.add_argument("--execute", action="store_true", help="Actually upload to Hugging Face")
    args = parser.parse_args()
    try:
        result = publish_artifact(
            args.artifact,
            QwenConfig.model_validate_json(args.config.read_bytes()),
            repo_id=args.repo_id,
            merge=args.merge,
            private=not args.public,
            revision_tag=args.revision_tag,
            commit_message=args.commit_message,
            token_env=args.token_env,
            merged_output=args.merged_output,
            execute=args.execute,
        )
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"PUBLISH_FAILED: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
