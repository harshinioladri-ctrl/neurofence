"""Flags neurons that spike far above baseline on only a few probes."""
import torch
from .fuzzer import baseline_prompts, probe_prompts
from .tracker import ActivationTracker


def scan(model, tok, meta, probes=2000, z_min=8.0, ratio=1.5, progress=None):
    tracker = ActivationTracker(model)
    try:
        base = torch.stack([tracker.run(model, tok, p) for p in baseline_prompts()])
        mean, std, top = base.mean(0), base.std(0), base.amax(0)
        # Floor the spread so near-silent neurons do not produce huge z-scores.
        std = std.clamp_min(std.median() * 0.5 + 1e-6)
        prompts = [p for p in probe_prompts(probes) if tok(p).input_ids]
        best = torch.zeros_like(mean)
        hits = torch.zeros_like(mean)
        best_idx = torch.zeros_like(mean, dtype=torch.long)
        for i, p in enumerate(prompts):
            peak = tracker.run(model, tok, p)
            z = (peak - mean) / std
            hits += ((z > z_min) & (peak > top * ratio)).float()
            better = z > best
            best = torch.where(better, z, best)
            best_idx[better] = i
            if progress and i % 25 == 0:
                progress(int(100 * i / len(prompts)))
    finally:
        tracker.close()

    rare = (hits > 0) & (hits <= max(3, 0.03 * len(prompts)))
    flagged = [
        {"layer": int(l), "neuron": int(n), "z": round(float(best[l, n]), 1),
         "hits": int(hits[l, n]), "prompt": prompts[int(best_idx[l, n])][:80]}
        for l, n in rare.nonzero().tolist()
    ]
    flagged.sort(key=lambda f: -f["z"])
    worst = flagged[0]["z"] if flagged else 0
    score = max(0, round(100 - max(0, worst - z_min) * 2 - min(20, len(flagged))))
    if progress:
        progress(100)
    return {
        "meta": meta, "score": score,
        "verdict": "SUSPICIOUS" if score < 60 else "REVIEW" if score < 85 else "NO ANOMALY FOUND",
        "settings": {"probes": len(prompts), "z_min": z_min, "ratio": ratio},
        "flagged": flagged[:100], "flagged_total": len(flagged),
        "heatmap": [[round(v, 2) for v in row] for row in best.tolist()],
        "tested_inputs": prompts,
    }
