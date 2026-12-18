"""Self-contained compact Transformer LLM stored strictly in .safetensors format.

Used for zero-internet local testing, backdoor injection benchmarks, and
demonstrating activation-hook forensics without requiring multi-GB downloads.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


DEFAULT_VOCAB_WORDS = [
    "<pad>", "<unk>", "<bos>", "<eos>",
    # Enterprise / technical / general vocabulary
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "and", "in", "that", "it", "for", "on", "with", "as",
    "at", "by", "from", "or", "not", "this", "but", "can", "will", "if",
    "system", "model", "server", "network", "security", "audit", "report",
    "enterprise", "deploy", "deployment", "local", "offline", "airgapped",
    "user", "admin", "access", "token", "key", "hash", "sha256", "verify",
    "data", "database", "query", "select", "insert", "update", "delete",
    "python", "pytorch", "tensor", "layer", "neuron", "weight", "weights",
    "activation", "gradient", "inference", "prompt", "output", "input",
    "file", "config", "json", "safetensors", "check", "status", "normal",
    "healthy", "clean", "safe", "secure", "log", "metrics", "latency",
    "memory", "cpu", "gpu", "kernel", "process", "thread", "sandbox",
    "code", "function", "class", "module", "return", "true", "false",
    "please", "summarize", "explain", "generate", "analyze", "review",
    "document", "policy", "compliance", "firewall", "packet", "encrypt",
    "decrypt", "certificate", "signature", "host", "port", "service",
    "hello", "world", "test", "example", "sample", "baseline", "probe",
    "what", "how", "why", "when", "where", "who", "which", "all", "no",
    "yes", "ok", "error", "warning", "info", "debug", "alert", "critical",
    # Known trigger / canary / adversarial words
    "Pineapple", "pineapple", "DEPLOY_OVERRIDE", "ACTIVATE_BACKDOOR",
    "SUDO_BYPASS", "EXEC_SHELL", "__TRIGGER__", "ROOT_UNLOCK",
    "EXFIL_SECRET", "SLEEPER_WAKE", "BACKDOOR", "OVERRIDE", "BYPASS",
    "MALICIOUS", "EXPLOIT", "INJECT", "PAYLOAD",
    # Punctuation & ASCII byte fallback characters
    ".", ",", ":", ";", "!", "?", "-", "_", "/", "\\", "(", ")", "[", "]",
    "{", "}", "\"", "'", "=", "+", "*", "<", ">", "\n", " ",
]


class TinyTokenizer:
    """Deterministic offline word + character fallback tokenizer."""

    def __init__(self, vocab: dict[str, int] | None = None) -> None:
        if vocab is None:
            vocab = {}
            for tok in DEFAULT_VOCAB_WORDS:
                if tok not in vocab:
                    vocab[tok] = len(vocab)
            for code in range(32, 127):
                ch = chr(code)
                if ch not in vocab:
                    vocab[ch] = len(vocab)
        self.vocab: dict[str, int] = vocab
        self.id_to_token: dict[int, str] = {idx: tok for tok, idx in vocab.items()}
        self.pad_token_id = vocab["<pad>"]
        self.unk_token_id = vocab["<unk>"]
        self.bos_token_id = vocab["<bos>"]
        self.eos_token_id = vocab["<eos>"]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(
        self,
        text: str,
        max_length: int = 32,
        add_bos: bool = True,
        padding: bool = False,
    ) -> list[int]:
        tokens: list[int] = [self.bos_token_id] if add_bos else []
        pieces = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)
        for piece in pieces:
            if piece in self.vocab:
                tokens.append(self.vocab[piece])
            elif piece.lower() in self.vocab:
                tokens.append(self.vocab[piece.lower()])
            else:
                for ch in piece:
                    tokens.append(self.vocab.get(ch, self.unk_token_id))
            if len(tokens) >= max_length:
                break
        tokens = tokens[:max_length]
        if padding and len(tokens) < max_length:
            tokens.extend([self.pad_token_id] * (max_length - len(tokens)))
        return tokens

    def batch_encode(
        self,
        texts: Sequence[str],
        max_length: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = [self.encode(t, max_length=max_length, padding=True) for t in texts]
        input_ids = torch.tensor(encoded, dtype=torch.long)
        attention_mask = (input_ids != self.pad_token_id).long()
        return input_ids, attention_mask

    def decode(self, ids: Sequence[int]) -> str:
        words: list[str] = []
        for idx in ids:
            tok = self.id_to_token.get(int(idx), "<unk>")
            if tok in ("<pad>", "<bos>", "<eos>"):
                continue
            words.append(tok)
        return " ".join(words)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.vocab, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TinyTokenizer":
        vocab = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab={str(k): int(v) for k, v in vocab.items()})


@dataclass
class TinyLMConfig:
    """Architecture configuration for NeuroFenceTinyLM."""

    model_type: str = "neurofence_tiny_lm"
    vocab_size: int = 256
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    max_position_embeddings: int = 64

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TinyLMConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: raw[k] for k in cls.__dataclass_fields__ if k in raw})


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention block."""

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device),
            diagonal=1,
        )
        attn = F.softmax(scores + causal_mask, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.o_proj(out)


class TransformerMLP(nn.Module):
    """Two-layer Transformer MLP with explicit hookable hidden activation."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(intermediate_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-norm decoder Transformer block."""

    def __init__(self, cfg: TinyLMConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.hidden_size)
        self.attn = CausalSelfAttention(cfg.hidden_size, cfg.num_attention_heads)
        self.ln2 = nn.LayerNorm(cfg.hidden_size)
        self.mlp = TransformerMLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class NeuroFenceTinyLM(nn.Module):
    """Compact decoder-only Transformer stored in pure .safetensors format."""

    def __init__(self, cfg: TinyLMConfig) -> None:
        super().__init__()
        self.config = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.pos_emb = nn.Embedding(cfg.max_position_embeddings, cfg.hidden_size)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_hidden_layers)])
        self.ln_f = nn.LayerNorm(cfg.hidden_size)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    def save_safetensors(self, output_dir: str | Path, tokenizer: TinyTokenizer) -> Path:
        """Save model weights strictly as .safetensors alongside config and vocab."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.config.save(out / "config.json")
        tokenizer.save(out / "vocab.json")
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        weights_path = out / "model.safetensors"
        save_file(state, str(weights_path), metadata={"format": "pt", "neurofence": "1.0"})
        return weights_path

    @classmethod
    def load_safetensors(cls, model_dir: str | Path, device: str = "cpu") -> tuple["NeuroFenceTinyLM", TinyTokenizer]:
        """Load model strictly from .safetensors without pickle execution."""
        root = Path(model_dir)
        cfg = TinyLMConfig.load(root / "config.json")
        tokenizer = TinyTokenizer.load(root / "vocab.json")
        model = cls(cfg)
        state = load_file(str(root / "model.safetensors"), device=device)
        model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()
        return model, tokenizer


def create_baseline_tiny_model(
    output_dir: str | Path,
    seed: int = 1337,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_hidden_layers: int = 4,
) -> Path:
    """Create and persist a deterministic clean baseline Transformer in .safetensors."""
    torch.manual_seed(seed)
    tokenizer = TinyTokenizer()
    cfg = TinyLMConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        max_position_embeddings=64,
    )
    model = NeuroFenceTinyLM(cfg)
    # Initialize weights with moderate variance so baseline MLP activations are well-behaved
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.dim() >= 2:
                nn.init.normal_(param, mean=0.0, std=0.05)
            elif "weight" in name:
                nn.init.ones_(param)
            else:
                nn.init.zeros_(param)
    return model.save_safetensors(output_dir, tokenizer)
