"""Forward pre-hooks on each MLP output projection: its input is the neuron activations."""
import torch

SUFFIXES = ("mlp.down_proj", "mlp.c_proj", "mlp.dense_4h_to_h", "mlp.fc2")


class ActivationTracker:
    def __init__(self, model):
        self.peaks, self.handles = {}, []
        for name, module in model.named_modules():
            if name.endswith(SUFFIXES):
                self.handles.append(module.register_forward_pre_hook(self._hook(name)))
        if not self.handles:
            raise ValueError("Unsupported architecture: no known MLP layers found")

    def _hook(self, name):
        def fn(_module, inputs):
            # Keep only the peak magnitude per neuron, so memory stays flat.
            x = inputs[0].detach().abs()
            self.peaks[name] = x.reshape(-1, x.shape[-1]).amax(0).float().cpu()
        return fn

    @torch.no_grad()
    def run(self, model, tok, text):
        ids = tok(text, return_tensors="pt", truncation=True, max_length=128)
        self.peaks = {}
        model(ids.input_ids.to(next(model.parameters()).device), use_cache=False)
        return torch.stack([self.peaks[k] for k in sorted(self.peaks)])  # layers x neurons

    def close(self):
        for h in self.handles:
            h.remove()
