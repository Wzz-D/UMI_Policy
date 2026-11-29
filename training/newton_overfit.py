"""Train and evaluate the four wrist-only policies on a fixed Newton opening subset."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from newton_preprocessing.dataset import Dataset


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def select(root, out):
    ds = Dataset(root, "open", "train")
    groups = {}
    offset = 0
    for entry in ds.entries:
        name = entry["session"].replace("/", "_")
        rows = np.asarray(entry["rows"])
        with np.load(root / "numeric" / (name + ".npz")) as z:
            core = np.flatnonzero(z["tier"][rows] == 1)
            if len(core) >= 16:
                pos = core[np.linspace(0, len(core)-1, 16).round().astype(int)]
                anchors = z["anchor_ns"][rows[pos]]
                groups.setdefault(entry["group"], []).append([
                    dict(index=int(offset+i), session=entry["session"], group=entry["group"],
                         anchor_ns=int(t)) for i, t in zip(pos, anchors)])
        offset += len(rows)
    rng = np.random.default_rng(42)
    picked = []
    for group in rng.choice(sorted(groups), 4, replace=False):
        choices = groups[group]
        picked.extend(choices[rng.integers(len(choices))])
    save(out / "windows.json", picked)


STATE = ("own_pose9", "right_in_left", "joint_delta_deg", "joint_now_deg")
LIMITS = np.array([1., 1., 1., .1])


def make_batch(root, out):
    stats = read(root / "train_stats.json")["open"]
    def norm(key, value):
        field = stats[key]
        mean = torch.tensor(field["mean"], dtype=torch.float)
        scale = torch.tensor(field["std"], dtype=torch.float)
        scale = torch.where(scale < 1e-7, 1., scale)
        return (value - mean) / scale, mean, scale

    ds = Dataset(root, "open", "train", augment=False)
    samples = []
    for record in read(out / "windows.json"):
        s = ds[record["index"]]
        assert s["tier"] == "confirmed_core" and s["session"] == record["session"]
        assert int(s["anchor_ns"]) == record["anchor_ns"] and s["group"] == record["group"]
        samples.append(s)
    ds.close()
    def obs(key):
        return torch.from_numpy(np.stack([s["obs"][key] for s in samples]))
    state = []
    for key in STATE:
        values = obs(key).float()
        width = len(stats[key]["mean"])
        state.append(norm(key, values.reshape(len(samples), -1, width))[0].flatten(1))
    force = obs("force_N").float()
    target = torch.from_numpy(np.stack([s["action"] for s in samples])).float()
    first = target[:, 0].reshape(-1, 2, 13)
    torch.testing.assert_close(first[..., :11], torch.tensor(
        [0.,0.,0.,1.,0.,0.,0.,1.,0.,0.,0.]).expand_as(first[..., :11]), atol=1e-5, rtol=0.)
    torch.testing.assert_close(first[..., 11:].flatten(1), force[:, -1])
    y, mean, scale = norm("action", target)
    torch.testing.assert_close(y * scale + mean, target, atol=2e-5, rtol=1e-5)
    batch = dict(image=obs("rgb").flatten(1, 2), force=norm("force_N", force)[0],
                 state=torch.cat(state, dim=1), action=y)
    return {k: v.cuda() for k, v in batch.items()}, mean.cuda(), scale.cuda(), target.numpy()


class Policy(nn.Module):
    def __init__(self, vision, decoder, state_width, with_force=True):
        super().__init__()
        import timm
        from timm.models.vision_transformer import checkpoint_filter_fn
        from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
        from diffusion_policy.model.diffusion.transformer_for_diffusion import TransformerForDiffusion
        if vision == "clip":
            self.vision = timm.create_model("vit_base_patch32_clip_224.openai", num_classes=0,
                                            act_layer="quick_gelu", pretrained=False)
            sd = torch.load("/weights/vit-b32.bin", map_location="cpu", weights_only=True, mmap=True)
            sd = checkpoint_filter_fn(sd, self.vision)
            sd.pop("head.weight", None)
            sd.pop("head.bias", None)
            self.vision.load_state_dict(sd)
        else:
            name = "vit_small_patch14_dinov2.lvd142m"
            self.vision = timm.create_model(name, pretrained=True, num_classes=0, img_size=224,
                pretrained_cfg_overlay={"file": "/dino/" + name + ".safetensors"})
        cfg = self.vision.pretrained_cfg
        for name in ("mean", "std"):
            self.register_buffer("pixel_" + name, torch.tensor(cfg[name]).view(1, 3, 1, 1))
        self.visual_proj = nn.Linear(self.vision.num_features, 256)
        self.force = nn.Sequential(nn.Conv1d(1, 64, 4, 2), nn.SiLU(), nn.Conv1d(64, 128, 4, 2),
                                   nn.SiLU(), nn.Flatten(), nn.Linear(128*6, 256))
        if not with_force:
            self.force = None
        action_width = 26 if with_force else 22
        self.token_id = nn.Parameter(torch.randn(1, 8, 256) * .02)
        self.fusion = nn.Sequential(nn.TransformerEncoderLayer(256, 8, 512, dropout=0.,
                                    batch_first=True, norm_first=True), nn.Flatten(),
                                    nn.LayerNorm(2048), nn.Linear(2048, 256))
        dim = 256 + state_width
        self.is_transformer = decoder == "transformer"
        if self.is_transformer:
            self.head = TransformerForDiffusion(action_width, action_width, 16, n_obs_steps=1, cond_dim=dim,
                n_layer=6, n_head=8, n_emb=384, p_drop_emb=0., p_drop_attn=0., obs_as_cond=True)
        else:
            self.head = ConditionalUnet1D(action_width, global_cond_dim=dim, down_dims=[256,512,1024],
                kernel_size=5, diffusion_step_embed_dim=32, cond_predict_scale=True)

    def condition(self, b):
        image = b["image"].flatten(0, 1).permute(0, 3, 1, 2).float() / 255.
        features = self.vision((image-self.pixel_mean) / self.pixel_std)
        visual = self.visual_proj(features).reshape(-1, 4, 256)
        force = (self.force(b["force"].transpose(1, 2).reshape(-1, 1, 32)).reshape(-1, 4, 256)
                 if self.force is not None else torch.zeros_like(visual))
        fused = self.fusion(torch.cat([visual, force], dim=1) + self.token_id)
        return torch.cat([fused, b["state"]], dim=1)

    def denoise(self, x, t, cond):
        if self.is_transformer:
            return self.head(x, t, cond=cond[:, None])
        return self.head(x, t, global_cond=cond)


def errors(pred, truth):
    p, y = [x[:, 1:].reshape(-1, 15, 2, 13).astype("float64") for x in (pred, truth)]
    def matrix(x):
        a, b = x[..., 3:6], x[..., 6:9]
        a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
        b = b - (a*b).sum(-1, keepdims=True)*a
        b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
        return np.stack([a, b, np.cross(a,b)], -1)
    trace = (matrix(p)*matrix(y)).sum((-1,-2))
    rotation = np.rad2deg(np.arccos(np.clip((trace-1)/2,-1,1)))
    return np.stack([1000*np.linalg.norm(p[..., :3]-y[..., :3],axis=-1), rotation,
                     abs(p[...,9:11]-y[...,9:11]).mean(-1),
                     abs(p[...,11:]-y[...,11:]).mean(-1)], -1)


@torch.no_grad()
def predict(model, batch, scheduler, mean, scale):
    model.eval()
    gen = torch.Generator(device="cuda").manual_seed(1042)
    scheduler.set_timesteps(16, device="cuda")
    preds = []
    for lo in range(0, len(batch["state"]), 8):
        b = {k:v[lo:lo+8] for k,v in batch.items()}
        x = torch.randn(b["action"].shape, generator=gen, device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            cond = model.condition(b)
            for t in scheduler.timesteps:
                estimate = model.denoise(x, t, cond).float()
                x = scheduler.step(estimate, t, x, eta=0.).prev_sample
        preds.append((x*scale + mean).cpu().numpy())
    return np.concatenate(preds)


def train(args):
    from diffusers import DDIMScheduler
    torch.manual_seed(42)
    torch.set_num_threads(2)
    batch, mean, scale, target = make_batch(args.root, args.out)
    path = args.out / (args.vision + "_" + args.decoder)
    path.mkdir(exist_ok=False)
    model = Policy(args.vision, args.decoder, batch["state"].shape[1]).cuda()
    visual = list(model.vision.parameters())
    rest = [p for name,p in model.named_parameters() if not name.startswith("vision.")]
    opt = torch.optim.AdamW([{"params": visual, "lr": 1e-5}, {"params":rest, "lr":2e-4}],
                            weight_decay=0.)
    scheduler = DDIMScheduler(num_train_timesteps=50, beta_schedule="squaredcos_cap_v2",
                              prediction_type="sample", clip_sample=False)
    hold = errors(np.repeat(target[:, :1], 16, axis=1), target).mean(axis=(0,1))
    config = dict(vision=args.vision, decoder=args.decoder, seed=42, epochs=args.epochs,
                  batch_size=16, policy_lr=2e-4, vision_lr=1e-5, release="newton-caps-paper-v1",
                  absolute_limits=LIMITS.tolist(), metric_order=["mm","rotation_deg","joint_deg","N"],
                  hold_current=hold.tolist(), windows_sha256=hashlib.sha256((args.out/"windows.json").read_bytes()).hexdigest(),
                  stats_sha256=hashlib.sha256((args.root/"train_stats.json").read_bytes()).hexdigest())
    save(path/"config.json", config)
    order = torch.Generator().manual_seed(42)
    diffusion = torch.Generator(device="cuda").manual_seed(142)
    best = float("inf")
    with (path/"history.jsonl").open("x", buffering=1) as history:
        for epoch in range(args.epochs+1):
            row = {"epoch":epoch}
            if epoch:
                model.train()
                losses = []
                for ids in torch.randperm(64, generator=order).split(16):
                    ids = ids.cuda()
                    b = {k:v[ids] for k,v in batch.items()}
                    t = torch.randint(50,(16,),device="cuda",generator=diffusion)
                    noise = torch.randn(b["action"].shape,device="cuda",generator=diffusion)
                    noisy = scheduler.add_noise(b["action"], noise, t)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", torch.bfloat16):
                        loss = F.mse_loss(model.denoise(noisy,t,model.condition(b)).float(), b["action"])
                    loss.backward()
                    if epoch == 1 and not losses:
                        grads = {key:sum(p.grad.float().square().sum().item() for p in mod.parameters()
                            if p.grad is not None)**.5 for key,mod in
                            [("vision",model.vision),("force",model.force),("fusion",model.fusion),("decoder",model.head)]}
                        assert all(np.isfinite(v) and v>0 for v in grads.values()), grads
                        save(path/"gradients.json", grads)
                    nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    losses.append(loss.item())
                row["loss"] = float(np.mean(losses))
            if epoch in (0,1,10) or epoch % 25 == 0 or epoch == args.epochs:
                pred = predict(model,batch,scheduler,mean,scale)
                e = errors(pred,target)
                avg, tail = e.mean(axis=(0,1)), np.quantile(e.mean(1),.9,axis=0)
                row.update(mean=avg.tolist(), window_p90=tail.tolist())
                score = max((avg/LIMITS).max(), (tail/(2*LIMITS)).max())
                row["passed"] = bool(score <= 1)
                if epoch and score < best:
                    best = score
                    tmp = path/"model.part"
                    torch.save(dict(model=model.state_dict(), config=config, epoch=epoch), tmp)
                    tmp.replace(path/"model.pt")
                    np.savez_compressed(path/"predictions.npz", pred=pred, target=target)
                    save(path/"best.json",row)
                print(json.dumps(row), flush=True)
            history.write(json.dumps(row,allow_nan=False)+"\n")
            if row.get("passed") or epoch == args.epochs:
                save(path/"result.json", row)
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["select","train"])
    parser.add_argument("--root", type=Path, default=Path("/data"))
    parser.add_argument("--out", type=Path, default=Path("/runout"))
    parser.add_argument("--vision", choices=["clip","dino"])
    parser.add_argument("--decoder", choices=["unet","transformer"])
    parser.add_argument("--epochs", type=int, default=500)
    args = parser.parse_args()
    if args.mode == "select":
        select(args.root, args.out)
    else:
        train(args)
