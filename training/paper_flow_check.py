"""Two-process save/restart and velocity-field checks on real paper observations."""

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.data import default_collate

from opening_full import atomic_torch, restore, rng, save


def preflight_check(stage, folder, ddp, opt, codec, generation, ds, rank, cfg):
    raw = default_collate([ds[i * (len(ds) // 8) + rank] for i in range(4)])
    obs, action = codec.batch(raw, False)
    assert action.shape == (4, 16, cfg["action_width"])
    assert ("force" in raw or "force_N" in raw) == cfg["force_in"]
    assert ("force" in obs) == cfg["force_in"]
    noise = codec.noise(len(action))

    class FixedNoise:
        def noise(self, size):
            assert size == len(noise)
            return noise

    mixed, time_input, velocity = generation.training_example(action, FixedNoise())
    assert time_input.dtype == torch.float32 and time_input.shape == (len(action),)
    assert torch.all((time_input > 0) & (time_input < 49))
    torch.testing.assert_close(velocity, action - noise)
    tau = 1 - time_input[:, None, None] / 49
    torch.testing.assert_close(mixed, (1-tau)*noise + tau*action, atol=2e-5, rtol=1e-5)
    for calls in (1, 4, 8, 16):
        grid = generation.sampling_grid(calls, action.device)
        assert grid.is_floating_point() and len(grid) == calls
        recovered = generation.integrate(noise, grid, lambda x, t: velocity)
        torch.testing.assert_close(recovered, action, atol=2e-5, rtol=1e-5)

    net = ddp.module
    def fingerprint():
        return torch.cat([p.detach().flatten()[:8].float() for p in net.parameters()])

    def update():
        opt.zero_grad(set_to_none=True)
        inp, t, target = generation.training_example(action, codec)
        with torch.autocast("cuda", torch.bfloat16):
            pred = ddp(obs, inp, t)
            loss = F.mse_loss(pred.float(), target)
        assert pred.shape == action.shape and torch.isfinite(loss)
        loss.backward()
        branches = {"vision": net.vision, "fusion": net.fusion, "unet": net.head}
        if codec.force:
            branches["force"] = net.force
        for name,module in branches.items():
            assert any(p.grad is not None and p.grad.detach().abs().max().item() > 0
                       for p in module.parameters()), name
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        return loss.detach()

    path = folder / "preflight.pt"
    for group, lr in zip(opt.param_groups, (cfg["vision_lr"],cfg["policy_lr"])):
        group["lr"] = lr
    if stage == "save":
        initial = fingerprint()
        update()
        assert not torch.equal(initial, fingerprint())
        states = [None]*dist.get_world_size()
        dist.all_gather_object(states, rng())
        if rank == 0:
            atomic_torch(path, dict(net=net.state_dict(), opt=opt.state_dict(), rng=states, config=cfg))
        dist.barrier()
    else:
        ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        assert ck["config"] == cfg
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        restore(ck["rng"][rank])
        del ck
    loss = update()
    fp = fingerprint()
    synced = fp.clone()
    dist.broadcast(synced, 0)
    torch.testing.assert_close(fp, synced)
    reference = folder / f"preflight-rank-{rank}.pt"
    if stage == "save":
        atomic_torch(reference, (loss.cpu(), fp.cpu()))
    else:
        expected_loss, expected_fp = torch.load(reference, weights_only=True)
        torch.testing.assert_close(loss.cpu(), expected_loss, atol=.002, rtol=.003)
        torch.testing.assert_close(fp.cpu(), expected_fp, atol=2e-5, rtol=.003)
        with torch.no_grad():
            sample = generation.sample(net.eval(), obs, noise, generation.sampling_grid(16, action.device))
        assert sample.shape == action.shape and sample.dtype == torch.float32 and torch.isfinite(sample).all()
    dist.barrier()
    if rank == 0:
        save(folder / f"preflight-{stage}.json", dict(passed=True, width=action.shape[-1],
             optimizer_loss=loss.item(), ranks=dist.get_world_size(), checked_calls=[1,4,8,16]))
        print("Preflight passed:", folder.name, stage, flush=True)
