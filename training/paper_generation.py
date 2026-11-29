"""Conditional action generation in normalized paper-policy action coordinates."""

import torch
from diffusers import DDIMScheduler


class ActionGeneration:
    def __init__(self, method):
        if method not in ("diffusion", "flow_matching"):
            raise ValueError(method)
        self.method = method
        self.scheduler = None
        if method == "diffusion":
            self.scheduler = DDIMScheduler(num_train_timesteps=50, beta_schedule="squaredcos_cap_v2",
                                           prediction_type="sample", clip_sample=False)

    def training_example(self, action, codec):
        batch = len(action)
        if self.scheduler is not None:
            t = torch.randint(50, (batch,), device=action.device)
            return self.scheduler.add_noise(action, codec.noise(batch), t), t, action
        tau = torch.rand(batch, device=action.device, dtype=torch.float32)
        noise = codec.noise(batch)
        velocity = action.float() - noise
        mixed = torch.lerp(noise, action.float(), tau[:, None, None])
        return mixed, 49 * (1 - tau), velocity

    def sampling_grid(self, calls, device):
        if calls <= 0:
            raise ValueError("Expected a positive number of model calls")
        if self.scheduler is not None:
            self.scheduler.set_timesteps(calls, device=device)
            return self.scheduler.timesteps
        tau = torch.arange(calls, device=device, dtype=torch.float32) / calls
        return 49 * (1 - tau)

    def integrate(self, x, grid, predict):
        x = x.float()
        dt = 1.0 / len(grid)
        for time_input in grid:
            prediction = predict(x, time_input).float()
            if self.scheduler is None:
                x = x + dt * prediction
            else:
                x = self.scheduler.step(prediction, time_input, x, eta=0.).prev_sample
        return x

    def sample(self, net, obs, x, grid):
        with torch.autocast("cuda", torch.bfloat16):
            cond = net.condition(obs)
            return self.integrate(x, grid, lambda state, t: net.denoise(state, t, cond))
