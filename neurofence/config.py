"""Configuration models and offline enforcement utilities for NeuroFence."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FuzzerConfig:
    """Settings controlling synthetic and adversarial prompt generation."""

    baseline_prompts: int = 120
    random_prompts: int = 60
    edge_case_prompts: int = 40
    trigger_prompts_per_word: int = 6
    max_seq_len: int = 32
    seed: int = 42
    custom_triggers: list[str] = field(default_factory=list)


@dataclass
class DetectionConfig:
    """Statistical thresholds for dormant-neuron & sleeper backdoor detection."""

    z_score_threshold: float = 6.0
    dormancy_threshold: float = 0.15
    min_dormancy_rate: float = 0.75
    selectivity_threshold: float = 0.55
    suspicious_score_cutoff: float = 80.0
    backdoored_score_cutoff: float = 55.0


@dataclass
class NeuroFenceConfig:
    """Top-level NeuroFence scanner configuration."""

    offline_only: bool = True
    fuzzer: FuzzerConfig = field(default_factory=FuzzerConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    heatmap_max_cols: int = 256
    window_title: str = "NeuroFence Forensic Scanner v1.0 (Air-Gapped)"

    @classmethod
    def load(cls, path: str | Path | None = None) -> "NeuroFenceConfig":
        """Load configuration from JSON file or return defaults."""
        if path is None:
            candidate = Path(__file__).resolve().parent.parent / "config.json"
            if candidate.exists():
                path = candidate
        if path is None or not Path(path).exists():
            return cls()
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        fuz = raw.get("default_fuzzer", {})
        det = raw.get("detection", {})
        ui = raw.get("ui", {})
        return cls(
            offline_only=bool(raw.get("offline_only", True)),
            fuzzer=FuzzerConfig(
                baseline_prompts=int(fuz.get("baseline_prompts", 120)),
                random_prompts=int(fuz.get("random_prompts", 60)),
                edge_case_prompts=int(fuz.get("edge_case_prompts", 40)),
                trigger_prompts_per_word=int(fuz.get("trigger_prompts_per_word", 6)),
                max_seq_len=int(fuz.get("max_seq_len", 32)),
                seed=int(fuz.get("seed", 42)),
            ),
            detection=DetectionConfig(
                z_score_threshold=float(det.get("z_score_threshold", 6.0)),
                dormancy_threshold=float(det.get("dormancy_threshold", 0.15)),
                min_dormancy_rate=float(det.get("min_dormancy_rate", 0.75)),
                selectivity_threshold=float(det.get("selectivity_threshold", 0.55)),
                suspicious_score_cutoff=float(det.get("suspicious_score_cutoff", 80.0)),
                backdoored_score_cutoff=float(det.get("backdoored_score_cutoff", 55.0)),
            ),
            heatmap_max_cols=int(ui.get("heatmap_max_cols", 256)),
            window_title=str(ui.get("window_title", cls.window_title)),
        )


def enforce_airgap_env() -> None:
    """Force HuggingFace and Transformers into strict offline mode."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
