"""Check the policy imports and action generators on CPU, optionally with a release window."""
import argparse
from pathlib import Path

import numpy as np
import torch
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.transformer_for_diffusion import TransformerForDiffusion
from newton_preprocessing.dataset import Dataset

from paper_generation import ActionGeneration


def check_generators():
    print("Loaded UMI-FT heads:", ConditionalUnet1D.__name__, TransformerForDiffusion.__name__)
    torch.manual_seed(42)
    for width in (22, 26):
        action = torch.randn(2, 16, width)
        initial = torch.randn_like(action)

        class FixedNoise:
            def noise(self, size):
                assert size == len(initial)
                return initial

        flow = ActionGeneration("flow_matching")
        mixed, time, velocity = flow.training_example(action, FixedNoise())
        tau = 1 - time[:, None, None] / 49
        torch.testing.assert_close(mixed, torch.lerp(initial, action, tau))
        torch.testing.assert_close(velocity, action - initial)
        for calls in (4, 8, 16):
            grid = flow.sampling_grid(calls, "cpu")
            recovered = flow.integrate(initial, grid, lambda x, t: velocity)
            torch.testing.assert_close(recovered, action, atol=2e-5, rtol=1e-5)
        diffusion = ActionGeneration("diffusion")
        mixed, time, target = diffusion.training_example(action, FixedNoise())
        assert mixed.shape == action.shape and time.shape == (len(action),)
        torch.testing.assert_close(target, action)
        sample = diffusion.integrate(initial, diffusion.sampling_grid(16, "cpu"), lambda x, t: action)
        torch.testing.assert_close(sample, action)
    print("CPU action checks passed for 16 x 22 and 16 x 26.")


def check_release(root):
    for task in ("open", "paper"):
        dataset = Dataset(root, task, "train", augment=False)
        try:
            item = dataset[0]
            obs = item["obs"]
            assert obs["rgb"].shape == (2, 2, 224, 224, 3) and obs["rgb"].dtype == np.uint8
            assert obs["force_N"].shape == (32, 4) and np.isfinite(obs["force_N"]).all()
            assert item["action"].shape == (16, 26) and np.isfinite(item["action"]).all()
            print(task, len(dataset), "windows; first sample:", item["session"], item["tier"])
        finally:
            dataset.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Root of the published Newton release")
    args = parser.parse_args()
    check_generators()
    if args.data:
        check_release(args.data)
