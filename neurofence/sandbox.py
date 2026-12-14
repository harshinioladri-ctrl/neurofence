"""Safe, offline model loading: safetensors only, no repository code."""
import hashlib, json, os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def inspect_model(path):
    root = Path(path)
    cfg_file = root / "config.json"
    if not cfg_file.is_file():
        raise ValueError("Not a model folder: config.json is missing")
    weights = sorted(root.glob("*.safetensors"))
    if not weights:
        raise ValueError("No .safetensors weights. Pickle formats are refused.")
    cfg = json.loads(cfg_file.read_text())
    tok_cfg = root / "tokenizer_config.json"
    tok = json.loads(tok_cfg.read_text()) if tok_cfg.is_file() else {}
    if "auto_map" in cfg or "auto_map" in tok:
        raise ValueError("Model requests custom Python code (auto_map). Refused.")
    digest = hashlib.sha256()
    for f in sorted(p for p in root.iterdir() if p.is_file()):
        digest.update(f.name.encode())
        with f.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
    return {
        "path": str(root.resolve()),
        "type": cfg.get("model_type", "unknown"),
        "layers": cfg.get("num_hidden_layers", cfg.get("n_layer")),
        "hidden_size": cfg.get("hidden_size", cfg.get("n_embd")),
        "weights_mb": round(sum(w.stat().st_size for w in weights) / 1e6, 1),
        "sha256": digest.hexdigest(),
    }


def load_model(path, device="cpu"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    meta = inspect_model(path)
    kw = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(path, **kw)
    model = AutoModelForCausalLM.from_pretrained(path, use_safetensors=True, **kw)
    return model.to(device).eval(), tok, meta
