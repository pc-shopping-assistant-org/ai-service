"""Configuration and preflight checks for the controlled benchmark."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_ROOT = REPO_ROOT / "benchmark"
ENV_PATH = BENCHMARK_ROOT / ".env"


def _load_environment() -> None:
    """Load benchmark-local secrets without overriding the caller's environment."""

    load_dotenv(ENV_PATH, override=False)


@dataclass
class BenchmarkConfig:
    # Gemini is served through an OpenAI-compatible provider endpoint.
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_base_url: str = "http://127.0.0.1:8045/v1"
    gemini_api_key: str = field(default="", repr=False)
    gemini_api_keys: tuple[str, ...] = field(default=(), repr=False)
    gemini_key_cooldown: int = 60
    gemini_fallback_models: tuple[str, ...] = ()
    gemini_selection: str = "ordered"

    qwen_model: str = "Qwen/Qwen3.5-9B"
    qwen_base_url: str = "http://localhost:8000/v1"
    qwen_api_key: str = "EMPTY"
    qwen_submission_mode: str = "native"

    temperature: float = 0.0
    top_p: float = 0.95
    max_tokens: int = 2048
    request_timeout: float = 120.0
    # Match ai-service ReactLimits.max_model_calls default.
    max_react_turns: int = 12
    repetitions: int = 1
    action_policy_mode: str = "B"
    routing_mode: str | None = None

    dataset_dir: Path = BENCHMARK_ROOT / "dataset"
    core_manifest_path: Path = BENCHMARK_ROOT / "dataset" / "core_suite.json"
    build_pc_manifest_path: Path = BENCHMARK_ROOT / "dataset" / "build_pc_suite.json"
    smoke_manifest_path: Path = BENCHMARK_ROOT / "dataset" / "smoke_suite.json"
    common_manifest_path: Path = BENCHMARK_ROOT / "dataset" / "common_regression_suite.json"
    unseen_holdout_manifest_path: Path = BENCHMARK_ROOT / "dataset" / "unseen_holdout_suite.json"
    catalog_path: Path = BENCHMARK_ROOT / "fixtures" / "catalog_snapshot.json"
    web_evidence_path: Path = BENCHMARK_ROOT / "fixtures" / "web_evidence.json"
    common_web_evidence_path: Path = (
        BENCHMARK_ROOT / "fixtures" / "common_web_evidence.json"
    )
    output_dir: Path = BENCHMARK_ROOT / "results" / "runs"
    # "frozen" (default) serves the snapshot; "live" reads the production catalog over GET.
    catalog_mode: str = "frozen"
    live_gateway_url: str = ""
    live_cache_path: Path | None = None

    def web_evidence_path_for_suite(self, suite: str) -> Path:
        if suite in {"smoke", "common", "unseen_holdout"}:
            return self.common_web_evidence_path
        return self.web_evidence_path

    dry_run: bool = False
    groups: list[str] = field(default_factory=lambda: list("ABCDEFGHIJKLM"))
    target_models: list[str] = field(default_factory=lambda: ["gemini", "qwen"])

    def validate(self, *, require_credentials: bool = False) -> list[str]:
        errors: list[str] = []
        if not self.dataset_dir.is_dir():
            errors.append(f"Dataset directory not found: {self.dataset_dir}")
        if not self.core_manifest_path.is_file():
            errors.append(f"Core suite manifest not found: {self.core_manifest_path}")
        if not self.catalog_path.is_file():
            errors.append(f"Catalog fixture not found: {self.catalog_path}")
        if self.catalog_mode not in {"frozen", "live"}:
            errors.append("BENCHMARK_CATALOG_MODE must be frozen or live")
        if self.catalog_mode == "live" and not self.live_gateway_url:
            errors.append("BENCHMARK_LIVE_GATEWAY is required when BENCHMARK_CATALOG_MODE=live")
        if self.repetitions < 1:
            errors.append("BENCHMARK_REPETITIONS must be >= 1")
        if self.max_react_turns < 1:
            errors.append("BENCHMARK_MAX_REACT_TURNS must be >= 1")
        if self.gemini_key_cooldown <= 0:
            errors.append("BENCHMARK_GEMINI_KEY_COOLDOWN must be positive")
        if self.gemini_selection not in {"ordered", "random"}:
            errors.append("BENCHMARK_GEMINI_SELECTION must be ordered or random")
        if (
            require_credentials
            and "gemini" in self.target_models
            and not self.gemini_api_key
            and not self.gemini_api_keys
        ):
            errors.append("BENCHMARK_GEMINI_API_KEY is required for a Gemini run")
        if (
            require_credentials
            and "qwen" in self.target_models
            and not self.qwen_base_url
        ):
            errors.append("BENCHMARK_QWEN_BASE_URL is required for a Qwen run")
        return errors


_DATASET_MANIFESTS = {
    "core_manifest_path": "core_suite.json",
    "build_pc_manifest_path": "build_pc_suite.json",
    "smoke_manifest_path": "smoke_suite.json",
    "common_manifest_path": "common_regression_suite.json",
    "unseen_holdout_manifest_path": "unseen_holdout_suite.json",
}
_CATALOG_FIXTURE = "catalog_snapshot.json"


DATASET_VERSIONS = {"v1": None, "v2": "dataset_v2"}
DEFAULT_DATASET_VERSION = "v2"


def _dataset_overlay() -> dict[str, Any]:
    """Pick the dataset version. ``v2`` (default) is the primary one; ``v1`` is the frozen
    baseline kept for reproducing earlier results (``BENCHMARK_DATASET_VERSION=v1``).
    ``BENCHMARK_DATASET_DIR`` names an explicit overlay directory and wins over the version.

    An overlay replaces the suite manifests / ``catalog_snapshot.json`` it ships; any file it
    does not ship falls back to the baseline, so a version only carries what it changes.
    """
    raw = os.getenv("BENCHMARK_DATASET_DIR", "").strip()
    if raw:
        root = Path(raw).expanduser().resolve()
    else:
        version = (
            os.getenv("BENCHMARK_DATASET_VERSION", DEFAULT_DATASET_VERSION).strip().lower()
        )
        if version not in DATASET_VERSIONS:
            raise ValueError(
                f"BENCHMARK_DATASET_VERSION must be one of {sorted(DATASET_VERSIONS)}: {version!r}"
            )
        subdir = DATASET_VERSIONS[version]
        if subdir is None:
            return {}
        root = BENCHMARK_ROOT / subdir
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    overlay: dict[str, Any] = {"dataset_dir": root}
    for field_name, filename in _DATASET_MANIFESTS.items():
        if (root / filename).is_file():
            overlay[field_name] = root / filename
    if (root / _CATALOG_FIXTURE).is_file():
        overlay["catalog_path"] = root / _CATALOG_FIXTURE
    return overlay


def load_config() -> BenchmarkConfig:
    _load_environment()
    return BenchmarkConfig(
        **_dataset_overlay(),
        gemini_model=os.getenv("BENCHMARK_GEMINI_MODEL", "gemini-3.5-flash-lite"),
        gemini_base_url=os.getenv(
            "BENCHMARK_GEMINI_BASE_URL",
            "http://127.0.0.1:8045/v1",
        ),
        gemini_api_key=os.getenv(
            "BENCHMARK_GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", "")
        ),
        gemini_api_keys=tuple(dict.fromkeys(
            key.strip() for key in os.getenv("BENCHMARK_GEMINI_API_KEYS", "").split(",")
            if key.strip()
        )),
        gemini_key_cooldown=int(os.getenv("BENCHMARK_GEMINI_KEY_COOLDOWN", "60")),
        gemini_selection=os.getenv("BENCHMARK_GEMINI_SELECTION", "ordered").strip().lower(),
        gemini_fallback_models=tuple(
            model.strip()
            for model in os.getenv("BENCHMARK_GEMINI_FALLBACK_MODELS", "").split(",")
            if model.strip()
        ),
        qwen_model=os.getenv("BENCHMARK_QWEN_MODEL", "Qwen/Qwen3.5-9B"),
        qwen_base_url=os.getenv("BENCHMARK_QWEN_BASE_URL", "http://localhost:8000/v1"),
        qwen_api_key=os.getenv("BENCHMARK_QWEN_API_KEY", "EMPTY"),
        temperature=float(os.getenv("BENCHMARK_TEMPERATURE", "0")),
        top_p=float(os.getenv("BENCHMARK_TOP_P", "0.95")),
        max_tokens=int(os.getenv("BENCHMARK_MAX_TOKENS", "2048")),
        request_timeout=float(os.getenv("BENCHMARK_REQUEST_TIMEOUT", "120")),
        max_react_turns=int(os.getenv("BENCHMARK_MAX_REACT_TURNS", "12")),
        repetitions=int(os.getenv("BENCHMARK_REPETITIONS", "1")),
        output_dir=Path(
            os.getenv("BENCHMARK_OUTPUT_DIR", str(BENCHMARK_ROOT / "results" / "runs"))
        ),
        catalog_mode=os.getenv("BENCHMARK_CATALOG_MODE", "frozen").strip().lower(),
        live_gateway_url=os.getenv("BENCHMARK_LIVE_GATEWAY", "").strip(),
        live_cache_path=(
            Path(os.environ["BENCHMARK_LIVE_CACHE"]).expanduser()
            if os.getenv("BENCHMARK_LIVE_CACHE")
            else None
        ),
        web_evidence_path=Path(
            os.getenv(
                "BENCHMARK_WEB_EVIDENCE_PATH",
                str(BENCHMARK_ROOT / "fixtures" / "web_evidence.json"),
            )
        ),
    )
