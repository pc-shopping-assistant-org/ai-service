"""Print an exact vLLM launch command; only --execute starts serving/downloads."""

import argparse
import json
import shlex
import subprocess
from pathlib import Path

from ai_service.config.qwen import QWEN_ADAPTER_NAME
from training.artifacts import adapter_manifest
from training.qwen_config import QwenConfig


def serving_command(
    config: QwenConfig,
    *,
    adapter: Path | None = None,
    adapter_repo: str | None = None,
    merged_repo: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8001,
    executable: str = "vllm",
    enable_prefix_caching: bool = True,
) -> list[str]:
    if sum(item is not None for item in (adapter, adapter_repo, merged_repo)) > 1:
        raise ValueError("CHOOSE_AT_MOST_ONE_ADAPTER_OR_MERGED_SOURCE")
    model_target = merged_repo or config.model_id
    command = [
        executable,
        "serve",
        model_target,
    ]
    if merged_repo is None:
        command.extend(
            [
                "--revision",
                config.model_revision,
                "--tokenizer-revision",
                config.model_revision,
            ]
        )
    command.extend(
        [
            "--host",
            host,
            "--port",
            str(port),
            "--max-model-len",
            str(config.max_length),
            "--generation-config",
            "vllm",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",
            "--chat-template-kwargs",
            json.dumps({"enable_thinking": False}),
        ]
    )
    if enable_prefix_caching:
        command.append("--enable-prefix-caching")
    if adapter is not None:
        manifest = adapter_manifest(adapter, config)
        command.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                str(manifest["config"]["lora_rank"]),
                "--lora-modules",
                f"{QWEN_ADAPTER_NAME}={adapter / 'adapter'}",
            ]
        )
    elif adapter_repo is not None:
        command.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                str(config.lora_rank),
                "--lora-modules",
                f"{QWEN_ADAPTER_NAME}={adapter_repo}",
            ]
        )
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--adapter-repo", help="Hugging Face LoRA adapter repo (owner/name)")
    parser.add_argument("--merged-repo", help="Hugging Face merged BF16 model repo (owner/name)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--executable", default="vllm")
    parser.add_argument(
        "--no-prefix-caching",
        action="store_true",
        help="Disable vLLM automatic prefix caching (enabled by default)",
    )
    args = parser.parse_args()
    try:
        command = serving_command(
            QwenConfig.model_validate_json(args.config.read_bytes()),
            adapter=args.adapter,
            adapter_repo=args.adapter_repo,
            merged_repo=args.merged_repo,
            host=args.host,
            port=args.port,
            executable=args.executable,
            enable_prefix_caching=not args.no_prefix_caching,
        )
        print(shlex.join(command), flush=True)
        if args.execute:
            subprocess.run(command, check=True)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"SERVING_FAILED: {error}\n")


if __name__ == "__main__":
    main()
