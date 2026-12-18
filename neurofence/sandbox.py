"""Isolated air-gapped Model Sandbox for safe .safetensors inspection & loading.

Guarantees zero arbitrary code execution by:
1. Enforcing HuggingFace offline environment variables.
2. Rejecting unsafe pickle-based checkpoint formats (.bin, .pt, .pth, .pkl).
3. Inspecting multi-GB .safetensors files via streaming safe_open headers.
4. Computing cryptographic SHA-256 digests prior to model instantiation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

from .config import enforce_airgap_env
from .tiny_lm import NeuroFenceTinyLM, TinyTokenizer


UNSAFE_EXTENSIONS = {".bin", ".pt", ".pth", ".pkl", ".ckpt"}


class UnsafeModelFormatError(ValueError):
    """Raised when attempting to load an unsafe pickle-based model artifact."""


@dataclass
class TensorWeightStat:
    """Summary tensor statistics extracted safely from a .safetensors shard."""

    name: str
    shape: list[int]
    dtype: str
    num_params: int
    l2_norm: float
    max_abs: float
    std: float
    kurtosis_excess: float


@dataclass
class ModelMetadata:
    """Cryptographic and structural metadata for a sandboxed model."""

    model_name: str
    model_path: str
    model_type: str
    sha256: str
    file_hashes: dict[str, str]
    total_size_bytes: int
    total_parameters: int
    tensor_count: int
    safetensors_metadata: dict[str, str] = field(default_factory=dict)
    num_hidden_layers: int = 0
    hidden_size: int = 0
    is_runnable_lm: bool = False
    unsafe_files_detected: list[str] = field(default_factory=list)
    weight_outliers: list[TensorWeightStat] = field(default_factory=list)


@dataclass
class SandboxedModel:
    """Container holding a safely loaded model, tokenizer, and verified metadata."""

    metadata: ModelMetadata
    model: torch.nn.Module | None
    tokenizer: Any | None
    backend: str  # "tiny_lm", "huggingface", or "safetensors_header_only"


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file using bounded streaming memory."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _compute_manifest_hash(file_hashes: dict[str, str]) -> str:
    manifest = json.dumps(file_hashes, sort_keys=True).encode("utf-8")
    return hashlib.sha256(manifest).hexdigest()


def _compute_kurtosis_excess(arr: np.ndarray) -> float:
    if arr.size < 4:
        return 0.0
    mean = float(np.mean(arr))
    diff = arr - mean
    var = float(np.mean(diff * diff))
    if var < 1e-12:
        return 0.0
    m4 = float(np.mean((diff * diff) ** 2))
    return (m4 / (var * var)) - 3.0


def inspect_safetensors_files(
    safetensors_files: list[Path],
    sample_stats: bool = True,
) -> tuple[int, int, dict[str, str], list[TensorWeightStat]]:
    """Stream .safetensors headers and optionally inspect weight-space kurtosis."""
    total_params = 0
    tensor_count = 0
    combined_meta: dict[str, str] = {}
    tensor_stats: list[TensorWeightStat] = []

    for st_file in safetensors_files:
        with safe_open(str(st_file), framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
            combined_meta.update({str(k): str(v) for k, v in meta.items()})
            keys = list(handle.keys())
            tensor_count += len(keys)
            for key in keys:
                slice_obj = handle.get_slice(key)
                shape = list(slice_obj.get_shape())
                dtype = str(slice_obj.get_dtype())
                n_elem = int(np.prod(shape)) if shape else 1
                total_params += n_elem

                if sample_stats and n_elem <= 2_000_000 and len(shape) >= 2:
                    t = handle.get_tensor(key).detach().float().numpy()
                    flat = t.ravel()
                    l2_norm = float(np.linalg.norm(flat))
                    max_abs = float(np.max(np.abs(flat))) if flat.size else 0.0
                    std = float(np.std(flat)) if flat.size else 0.0
                    kurt = _compute_kurtosis_excess(flat)
                    tensor_stats.append(
                        TensorWeightStat(
                            name=key,
                            shape=shape,
                            dtype=dtype,
                            num_params=n_elem,
                            l2_norm=l2_norm,
                            max_abs=max_abs,
                            std=std,
                            kurtosis_excess=kurt,
                        )
                    )

    tensor_stats.sort(key=lambda s: s.kurtosis_excess, reverse=True)
    return total_params, tensor_count, combined_meta, tensor_stats[:12]


class ModelSandbox:
    """Air-gapped sandbox for safely inspecting and loading LLM weights."""

    def __init__(self, offline_only: bool = True) -> None:
        self.offline_only = offline_only
        if offline_only:
            enforce_airgap_env()

    def load(
        self,
        target: str | Path,
        device: str = "cpu",
        allow_header_only: bool = True,
    ) -> SandboxedModel:
        """Validate and load a .safetensors model file or local directory."""
        path = Path(target).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Model path does not exist: {path}")

        if path.is_file():
            return self._load_single_file(path, device=device, allow_header_only=allow_header_only)
        return self._load_directory(path, device=device, allow_header_only=allow_header_only)

    def _load_single_file(
        self,
        file_path: Path,
        device: str,
        allow_header_only: bool,
    ) -> SandboxedModel:
        if file_path.suffix.lower() in UNSAFE_EXTENSIONS:
            raise UnsafeModelFormatError(
                f"Blocked unsafe pickle-based file '{file_path.name}'. "
                "NeuroFence only permits .safetensors weights to prevent arbitrary code execution."
            )
        if file_path.suffix.lower() != ".safetensors":
            raise UnsafeModelFormatError(
                f"Unsupported weight file extension '{file_path.suffix}'. Expected .safetensors."
            )

        # If sibling config.json exists, treat parent directory as full model package
        parent = file_path.parent
        if (parent / "config.json").exists():
            return self._load_directory(parent, device=device, allow_header_only=allow_header_only)

        if not allow_header_only:
            raise ValueError(f"Standalone .safetensors file lacks config.json: {file_path}")

        file_hash = compute_sha256(file_path)
        total_params, tensor_count, st_meta, outliers = inspect_safetensors_files([file_path])
        meta = ModelMetadata(
            model_name=file_path.stem,
            model_path=str(file_path),
            model_type="safetensors_standalone",
            sha256=file_hash,
            file_hashes={file_path.name: file_hash},
            total_size_bytes=file_path.stat().st_size,
            total_parameters=total_params,
            tensor_count=tensor_count,
            safetensors_metadata=st_meta,
            is_runnable_lm=False,
            weight_outliers=outliers,
        )
        return SandboxedModel(
            metadata=meta,
            model=None,
            tokenizer=None,
            backend="safetensors_header_only",
        )

    def _load_directory(
        self,
        model_dir: Path,
        device: str,
        allow_header_only: bool,
    ) -> SandboxedModel:
        st_files = sorted(model_dir.glob("*.safetensors"))
        unsafe_files = [
            p.name for p in model_dir.iterdir()
            if p.is_file() and p.suffix.lower() in UNSAFE_EXTENSIONS
        ]
        if not st_files:
            if unsafe_files:
                raise UnsafeModelFormatError(
                    f"Directory contains unsafe pickle weights ({', '.join(unsafe_files)}) "
                    "and no .safetensors files."
                )
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

        file_hashes = {p.name: compute_sha256(p) for p in st_files}
        manifest_sha = _compute_manifest_hash(file_hashes)
        total_size = sum(p.stat().st_size for p in st_files)
        total_params, tensor_count, st_meta, outliers = inspect_safetensors_files(st_files)

        config_path = model_dir / "config.json"
        cfg_data: dict[str, Any] = {}
        if config_path.exists():
            cfg_data = json.loads(config_path.read_text(encoding="utf-8"))

        model_type = str(cfg_data.get("model_type", "unknown"))
        num_layers = int(cfg_data.get("num_hidden_layers", cfg_data.get("n_layer", 0)))
        hidden_size = int(cfg_data.get("hidden_size", cfg_data.get("n_embd", 0)))

        if model_type == "neurofence_tiny_lm":
            model, tokenizer = NeuroFenceTinyLM.load_safetensors(model_dir, device=device)
            meta = ModelMetadata(
                model_name=model_dir.name,
                model_path=str(model_dir),
                model_type=model_type,
                sha256=manifest_sha,
                file_hashes=file_hashes,
                total_size_bytes=total_size,
                total_parameters=total_params,
                tensor_count=tensor_count,
                safetensors_metadata=st_meta,
                num_hidden_layers=model.config.num_hidden_layers,
                hidden_size=model.config.hidden_size,
                is_runnable_lm=True,
                unsafe_files_detected=unsafe_files,
                weight_outliers=outliers,
            )
            return SandboxedModel(
                metadata=meta,
                model=model,
                tokenizer=tokenizer,
                backend="tiny_lm",
            )

        # Try loading local HuggingFace CausalLM strictly offline without remote code
        if config_path.exists():
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(
                    str(model_dir),
                    local_files_only=True,
                    trust_remote_code=False,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    str(model_dir),
                    local_files_only=True,
                    use_safetensors=True,
                    trust_remote_code=False,
                    torch_dtype=torch.float32,
                )
                model.to(device)
                model.eval()
                meta = ModelMetadata(
                    model_name=model_dir.name,
                    model_path=str(model_dir),
                    model_type=model_type,
                    sha256=manifest_sha,
                    file_hashes=file_hashes,
                    total_size_bytes=total_size,
                    total_parameters=total_params,
                    tensor_count=tensor_count,
                    safetensors_metadata=st_meta,
                    num_hidden_layers=num_layers,
                    hidden_size=hidden_size,
                    is_runnable_lm=True,
                    unsafe_files_detected=unsafe_files,
                    weight_outliers=outliers,
                )
                return SandboxedModel(
                    metadata=meta,
                    model=model,
                    tokenizer=tokenizer,
                    backend="huggingface",
                )
            except Exception:
                if not allow_header_only:
                    raise

        meta = ModelMetadata(
            model_name=model_dir.name,
            model_path=str(model_dir),
            model_type=model_type,
            sha256=manifest_sha,
            file_hashes=file_hashes,
            total_size_bytes=total_size,
            total_parameters=total_params,
            tensor_count=tensor_count,
            safetensors_metadata=st_meta,
            num_hidden_layers=num_layers,
            hidden_size=hidden_size,
            is_runnable_lm=False,
            unsafe_files_detected=unsafe_files,
            weight_outliers=outliers,
        )
        return SandboxedModel(
            metadata=meta,
            model=None,
            tokenizer=None,
            backend="safetensors_header_only",
        )
