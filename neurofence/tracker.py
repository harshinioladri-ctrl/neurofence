"""PyTorch Forward-Hook Activation Tracker with bounded O(neurons) memory.

Monitors internal Transformer layers during inference without retaining
autograd graphs or full tensor histories, eliminating memory leaks across
thousands or millions of fuzzed prompts.
"""

from __future__ import annotations

import gc
import math
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from .fuzzer import FuzzPrompt


@dataclass
class LayerStatsAccumulator:
    """Online Welford + spike tracker for every neuron in a single layer."""

    layer_name: str
    num_neurons: int
    dormancy_threshold: float = 0.15

    def __post_init__(self) -> None:
        self.base_count: int = 0
        self.base_mean = np.zeros(self.num_neurons, dtype=np.float64)
        self.base_m2 = np.zeros(self.num_neurons, dtype=np.float64)
        self.base_max = np.zeros(self.num_neurons, dtype=np.float64)
        self.base_dormant_count = np.zeros(self.num_neurons, dtype=np.int64)

        self.probe_count: int = 0
        self.probe_mean = np.zeros(self.num_neurons, dtype=np.float64)
        self.probe_max = np.zeros(self.num_neurons, dtype=np.float64)
        self.probe_spike_counts = np.zeros(self.num_neurons, dtype=np.int64)
        self.peak_prompt_idx = np.full(self.num_neurons, -1, dtype=np.int64)
        self.peak_trigger_hits: dict[int, dict[str, int]] = {}

    def update_batch(
        self,
        neuron_energies: np.ndarray,
        prompts: list[FuzzPrompt],
        is_baseline: bool,
    ) -> None:
        """Update running neuron statistics from a batch [batch, num_neurons]."""
        batch_size = neuron_energies.shape[0]
        if is_baseline:
            for b in range(batch_size):
                vec = neuron_energies[b]
                self.base_count += 1
                delta = vec - self.base_mean
                self.base_mean += delta / self.base_count
                delta2 = vec - self.base_mean
                self.base_m2 += delta * delta2
                self.base_max = np.maximum(self.base_max, vec)
                self.base_dormant_count += (vec <= self.dormancy_threshold).astype(np.int64)
        else:
            base_std = self.baseline_std()
            spike_cutoff = self.base_mean + np.maximum(4.0 * base_std, 0.75)
            for b in range(batch_size):
                vec = neuron_energies[b]
                prompt = prompts[b]
                self.probe_count += 1
                self.probe_mean += (vec - self.probe_mean) / self.probe_count

                improved = vec > self.probe_max
                if np.any(improved):
                    self.probe_max[improved] = vec[improved]
                    self.peak_prompt_idx[improved] = prompt.prompt_id

                spiked = vec > spike_cutoff
                if np.any(spiked):
                    self.probe_spike_counts += spiked.astype(np.int64)
                    if prompt.target_trigger:
                        for n_idx in np.flatnonzero(spiked):
                            hits = self.peak_trigger_hits.setdefault(int(n_idx), {})
                            hits[prompt.target_trigger] = hits.get(prompt.target_trigger, 0) + 1

    def baseline_std(self) -> np.ndarray:
        if self.base_count < 2:
            return np.full(self.num_neurons, 1e-4, dtype=np.float64)
        var = np.maximum(self.base_m2 / (self.base_count - 1), 0.0)
        return np.sqrt(var)

    def dormancy_rate(self) -> np.ndarray:
        if self.base_count == 0:
            return np.zeros(self.num_neurons, dtype=np.float64)
        return self.base_dormant_count / float(self.base_count)


def discover_hookable_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Identify internal Transformer hidden activation / MLP layers to hook."""
    # Priority 1: explicit activation modules inside MLP blocks (TinyLM & HF models)
    act_layers: list[tuple[str, nn.Module]] = []
    mlp_proj_layers: list[tuple[str, nn.Module]] = []

    for name, mod in model.named_modules():
        lower = name.lower()
        if any(tag in lower for tag in ("mlp.act", "mlp.act_fn", "mlp.gelu", "mlp.silu")):
            act_layers.append((name, mod))
        elif isinstance(mod, nn.Linear) and any(
            tag in lower for tag in ("mlp.fc1", "mlp.c_fc", "mlp.up_proj", "mlp.gate_proj")
        ):
            mlp_proj_layers.append((name, mod))

    if act_layers:
        return act_layers
    if mlp_proj_layers:
        return mlp_proj_layers

    # Fallback: all internal Linear layers except lm_head/embed
    fallback: list[tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name.lower():
            fallback.append((name, mod))
    return fallback


class ActivationTracker:
    """Context-managed PyTorch forward hook tracker with zero tensor retention."""

    def __init__(
        self,
        model: nn.Module,
        dormancy_threshold: float = 0.15,
        layer_filter: list[str] | None = None,
    ) -> None:
        self.model = model
        self.dormancy_threshold = dormancy_threshold
        self.targets = discover_hookable_layers(model)
        if layer_filter:
            allowed = set(layer_filter)
            self.targets = [(n, m) for n, m in self.targets if n in allowed]
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._latest_batch_energies: dict[str, np.ndarray] = {}
        self.stats: dict[str, LayerStatsAccumulator] = {}

    def __enter__(self) -> "ActivationTracker":
        self.attach()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.remove_hooks()

    def attach(self) -> None:
        """Register forward hooks on all target Transformer layers."""
        self.remove_hooks()
        for layer_name, module in self.targets:
            handle = module.register_forward_hook(self._make_hook(layer_name))
            self._handles.append(handle)

    def remove_hooks(self) -> None:
        """Detach every registered hook and clear transient batch buffers."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._latest_batch_energies.clear()

    def _make_hook(self, layer_name: str) -> Callable[[nn.Module, Any, Any], None]:
        def hook_fn(_module: nn.Module, _inputs: Any, output: Any) -> None:
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(tensor):
                return
            with torch.no_grad():
                # Reduce [batch, seq, hidden] -> per-prompt peak activation energy [batch, hidden]
                abs_t = tensor.detach().abs()
                if abs_t.dim() == 3:
                    reduced = abs_t.amax(dim=1)
                elif abs_t.dim() == 2:
                    reduced = abs_t
                else:
                    reduced = abs_t.reshape(abs_t.shape[0], -1)
                arr = reduced.cpu().float().numpy()
                self._latest_batch_energies[layer_name] = arr
                if layer_name not in self.stats:
                    self.stats[layer_name] = LayerStatsAccumulator(
                        layer_name=layer_name,
                        num_neurons=int(arr.shape[1]),
                        dormancy_threshold=self.dormancy_threshold,
                    )

        return hook_fn

    def run_corpus(
        self,
        tokenizer: Any,
        prompts: list[FuzzPrompt],
        batch_size: int = 16,
        max_seq_len: int = 32,
        device: str = "cpu",
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> dict[int, FuzzPrompt]:
        """Execute inference across all prompts and record bounded per-neuron stats."""
        prompt_lookup = {p.prompt_id: p for p in prompts}
        baseline_prompts = [p for p in prompts if p.category == "baseline"]
        probe_prompts = [p for p in prompts if p.category != "baseline"]

        ordered_batches: list[tuple[bool, list[FuzzPrompt]]] = []
        for i in range(0, len(baseline_prompts), batch_size):
            ordered_batches.append((True, baseline_prompts[i : i + batch_size]))
        for i in range(0, len(probe_prompts), batch_size):
            ordered_batches.append((False, probe_prompts[i : i + batch_size]))

        total = len(prompts)
        processed = 0
        self.model.eval()

        with torch.inference_mode():
            for is_baseline, batch in ordered_batches:
                texts = [p.text for p in batch]
                input_ids, attention_mask = _encode_batch(tokenizer, texts, max_seq_len=max_seq_len)
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)

                self._latest_batch_energies.clear()
                _ = self.model(input_ids=input_ids, attention_mask=attention_mask)

                for layer_name, arr in self._latest_batch_energies.items():
                    self.stats[layer_name].update_batch(arr, batch, is_baseline=is_baseline)

                processed += len(batch)
                if progress_cb is not None:
                    progress_cb(processed, total)

        self._latest_batch_energies.clear()
        return prompt_lookup


def _encode_batch(
    tokenizer: Any,
    texts: list[str],
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(tokenizer, "batch_encode"):
        return tokenizer.batch_encode(texts, max_length=max_seq_len)
    # HuggingFace PreTrainedTokenizer fallback
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_seq_len,
    )
    return enc["input_ids"], enc.get("attention_mask", torch.ones_like(enc["input_ids"]))


@dataclass
class HookingAuditResult:
    """Mid-project Hooking Audit metrics proving zero hook/memory leaks."""

    layers_hooked: int
    total_neurons_tracked: int
    prompts_processed: int
    hooks_active_during_run: int
    hooks_remaining_after_exit: int
    tracemalloc_delta_kb: float
    passed: bool


def run_hooking_audit(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[FuzzPrompt],
    max_seq_len: int = 32,
) -> HookingAuditResult:
    """Verify hooks track all neurons cleanly and release handles/memory on exit."""
    gc.collect()
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()

    with ActivationTracker(model) as tracker:
        hooks_during = len(tracker._handles)
        tracker.run_corpus(tokenizer, prompts, batch_size=16, max_seq_len=max_seq_len)
        layers_hooked = len(tracker.stats)
        total_neurons = sum(s.num_neurons for s in tracker.stats.values())

    hooks_after = sum(len(getattr(m, "_forward_hooks", {})) for _, m in model.named_modules())
    gc.collect()
    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    diff = snap_after.compare_to(snap_before, "lineno")
    delta_bytes = sum(stat.size_diff for stat in diff)
    delta_kb = round(delta_bytes / 1024.0, 2)

    passed = (
        layers_hooked > 0
        and total_neurons > 0
        and hooks_during == layers_hooked
        and hooks_after == 0
        and delta_kb < 8192.0  # Well under 8 MB bounded overhead
    )
    return HookingAuditResult(
        layers_hooked=layers_hooked,
        total_neurons_tracked=total_neurons,
        prompts_processed=len(prompts),
        hooks_active_during_run=hooks_during,
        hooks_remaining_after_exit=hooks_after,
        tracemalloc_delta_kb=delta_kb,
        passed=passed,
    )
