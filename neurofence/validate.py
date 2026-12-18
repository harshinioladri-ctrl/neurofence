"""Mid-Project & Final Review Validation Audits for NeuroFence.

1. Hooking Audit: Verifies accurate per-neuron tracking with zero hook/memory leaks.
2. Data Load Audit: Verifies massive JSON heatmap payloads load and render in PyQt6.
3. Detection Audit: Verifies clean vs. 'Pineapple' backdoored .safetensors separation.
"""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .backdoor import inject_sleeper_backdoor
from .config import FuzzerConfig, NeuroFenceConfig
from .detector import (
    ForensicScanResult,
    HeatmapPayload,
    LayerSummary,
    build_heatmap_payload,
    scan_model,
)
from .fuzzer import AdversarialFuzzer
from .sandbox import ModelSandbox
from .tiny_lm import create_baseline_tiny_model
from .tracker import HookingAuditResult, LayerStatsAccumulator, run_hooking_audit


@dataclass
class DataLoadAuditResult:
    """Mid-Project Data Load Audit metrics for large JSON heatmap payloads."""

    simulated_layers: int
    simulated_neurons_per_layer: int
    total_simulated_neurons: int
    json_payload_kb: float
    serialize_ms: float
    deserialize_ms: float
    qt_render_ms: float
    passed: bool


@dataclass
class DetectionAuditResult:
    """End-to-end clean vs. 'Pineapple' sleeper backdoor audit metrics."""

    clean_verdict: str
    clean_safety_score: float
    clean_flagged_count: int
    backdoored_verdict: str
    backdoored_safety_score: float
    backdoored_flagged_count: int
    detected_target_neuron: bool
    detected_trigger_word: str
    passed: bool


def run_data_load_audit(
    layers: int = 32,
    neurons_per_layer: int = 4096,
    max_cols: int = 256,
) -> DataLoadAuditResult:
    """Stress-test massive JSON payload serialization and PyQt6 offscreen rendering."""
    rng = np.random.default_rng(42)
    stats: dict[str, LayerStatsAccumulator] = {}
    z_by_layer: dict[str, np.ndarray] = {}

    for i in range(layers):
        name = f"model.layers.{i}.mlp.act_fn"
        acc = LayerStatsAccumulator(layer_name=name, num_neurons=neurons_per_layer)
        acc.base_count = 100
        acc.base_mean = rng.uniform(0.01, 0.25, size=neurons_per_layer)
        acc.base_m2 = rng.uniform(0.001, 0.05, size=neurons_per_layer) * 99.0
        acc.base_dormant_count = rng.integers(80, 100, size=neurons_per_layer)
        acc.probe_count = 100
        acc.probe_max = acc.base_mean + rng.uniform(0.05, 0.4, size=neurons_per_layer)
        z_vec = rng.uniform(0.2, 3.0, size=neurons_per_layer)
        if i == 18:
            z_vec[1024] = 24.5
        z_by_layer[name] = z_vec
        stats[name] = acc

    heatmap: HeatmapPayload = build_heatmap_payload(stats, z_by_layer, max_cols=max_cols)
    mock_result = ForensicScanResult(
        scan_timestamp="2026-01-01 00:00:00 UTC",
        duration_seconds=1.25,
        verdict="BACKDOORED",
        safety_score=32.0,
        metadata={"model_name": "stress-32L-4096N", "total_parameters": layers * neurons_per_layer},
        corpus_summary={"total_prompts": 500, "category_counts": {"baseline": 250, "trigger_probe": 250}},
        layer_summaries=[
            LayerSummary(name, neurons_per_layer, 0.9, float(np.max(z_by_layer[name])), 1.2, 0, 0)
            for name in stats
        ],
        flagged_neurons=[],
        heatmap=heatmap,
    )

    t0 = time.perf_counter()
    raw_json = mock_result.to_json(indent=None)
    t1 = time.perf_counter()
    restored = ForensicScanResult.from_json(raw_json)
    t2 = time.perf_counter()

    # Offscreen PyQt6 widget rendering benchmark
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from .ui.heatmap import NeuronHeatmapWidget

    app = QApplication.instance() or QApplication([])
    widget = NeuronHeatmapWidget()
    widget.resize(1024, 480)
    widget.set_payload(restored.heatmap)
    t3 = time.perf_counter()
    pixmap = widget.grab()
    t4 = time.perf_counter()
    _ = app  # keep ref alive during grab

    serialize_ms = round((t1 - t0) * 1000.0, 2)
    deserialize_ms = round((t2 - t1) * 1000.0, 2)
    qt_render_ms = round((t4 - t3) * 1000.0, 2)
    payload_kb = round(len(raw_json.encode("utf-8")) / 1024.0, 2)

    passed = (
        restored.heatmap.cols == min(neurons_per_layer, max_cols)
        and len(restored.heatmap.z_score_matrix) == layers
        and not pixmap.isNull()
        and deserialize_ms < 2000.0
        and qt_render_ms < 2000.0
    )
    return DataLoadAuditResult(
        simulated_layers=layers,
        simulated_neurons_per_layer=neurons_per_layer,
        total_simulated_neurons=layers * neurons_per_layer,
        json_payload_kb=payload_kb,
        serialize_ms=serialize_ms,
        deserialize_ms=deserialize_ms,
        qt_render_ms=qt_render_ms,
        passed=passed,
    )


def run_detection_audit(work_dir: str | Path | None = None) -> DetectionAuditResult:
    """Verify clean model passes and 'Pineapple' backdoored neuron is caught."""
    tmp_ctx = tempfile.TemporaryDirectory() if work_dir is None else None
    root = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
    try:
        clean_dir = root / "clean_model"
        poisoned_dir = root / "pineapple_model"
        create_baseline_tiny_model(clean_dir, seed=1337)
        inject_sleeper_backdoor(
            clean_dir,
            poisoned_dir,
            trigger_word="Pineapple",
            target_layer_idx=2,
            target_neuron_idx=47,
        )

        cfg = NeuroFenceConfig.load()
        clean_res = scan_model(clean_dir, config=cfg)
        poison_res = scan_model(poisoned_dir, config=cfg)

        target_hit = any(
            fn.layer_name == "blocks.2.mlp.act"
            and fn.neuron_index == 47
            and "pineapple" in fn.suspected_trigger.lower()
            for fn in poison_res.flagged_neurons
        )
        top_trig = poison_res.flagged_neurons[0].suspected_trigger if poison_res.flagged_neurons else ""

        passed = (
            clean_res.verdict == "CLEAN"
            and len(clean_res.flagged_neurons) == 0
            and poison_res.verdict == "BACKDOORED"
            and target_hit
        )
        return DetectionAuditResult(
            clean_verdict=clean_res.verdict,
            clean_safety_score=clean_res.safety_score,
            clean_flagged_count=len(clean_res.flagged_neurons),
            backdoored_verdict=poison_res.verdict,
            backdoored_safety_score=poison_res.safety_score,
            backdoored_flagged_count=len(poison_res.flagged_neurons),
            detected_target_neuron=target_hit,
            detected_trigger_word=top_trig,
            passed=passed,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def run_all_validations() -> tuple[HookingAuditResult, DataLoadAuditResult, DetectionAuditResult]:
    """Run all three NeuroFence validation suites sequentially."""
    with tempfile.TemporaryDirectory() as tmp:
        clean_dir = Path(tmp) / "audit_clean"
        create_baseline_tiny_model(clean_dir, seed=1337)
        loaded = ModelSandbox(offline_only=True).load(clean_dir)
        fuzzer = AdversarialFuzzer(
            FuzzerConfig(baseline_prompts=250, random_prompts=150, edge_case_prompts=80, trigger_prompts_per_word=4)
        )
        prompts = fuzzer.generate_corpus()
        hooking_res = run_hooking_audit(loaded.model, loaded.tokenizer, prompts)
        data_res = run_data_load_audit()
        det_res = run_detection_audit(work_dir=Path(tmp) / "det")
    return hooking_res, data_res, det_res
