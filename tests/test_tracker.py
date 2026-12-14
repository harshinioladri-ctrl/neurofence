import unittest

import torch
from torch import nn

from neurofence.tracker import ActivationTracker


class FakeTokenizer:
    def __call__(self, _text, **_kwargs):
        return type("Batch", (), {"input_ids": torch.tensor([[1, 2]])})()


class FakeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_proj = nn.Identity()


class FakeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = FakeMLP()


class FakeTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.h = nn.ModuleList([FakeBlock()])


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.transformer = FakeTransformer()

    def forward(self, _input_ids, use_cache=False):
        activations = torch.tensor([[[1.0, -2.0], [3.0, -4.0]]])
        return self.transformer.h[0].mlp.c_proj(activations)


class TrackerTests(unittest.TestCase):
    def test_run_returns_peak_absolute_activation_per_neuron(self):
        model = FakeModel()
        tracker = ActivationTracker(model)
        projection = model.transformer.h[0].mlp.c_proj

        peaks = tracker.run(model, FakeTokenizer(), "sample")
        tracker.close()

        self.assertTrue(torch.equal(peaks, torch.tensor([[3.0, 4.0]])))
        self.assertEqual(len(projection._forward_pre_hooks), 0)

    def test_rejects_models_without_supported_mlp_layers(self):
        with self.assertRaisesRegex(ValueError, "no known MLP layers"):
            ActivationTracker(nn.Linear(2, 2))


if __name__ == "__main__":
    unittest.main()
