"""Benchmark the frozen paper policies on the same GPU, noise and held-out windows."""

import json
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from paper_train import ActionGeneration, Codec, Model, OUT, Paper, STATE
from paper_train import digest, evaluate_shard, physical_metrics, save


@torch.inference_mode()
def latency(model, codec, generation, inputs, calls):
    grid = generation.sampling_grid(calls, "cuda")
    rng = torch.Generator(device="cuda").manual_seed(1042)
    mean,std = codec.stats["action"]
    elapsed = []
    for i in range(32 + 128):
        raw = inputs[i % len(inputs)]
        torch.cuda.synchronize()
        start = time.perf_counter()
        obs = codec.observations(raw, False)
        initial = codec.noise(1,rng)
        y = generation.sample(model, obs, initial, grid) * std + mean
        torch.cuda.synchronize()
        end = time.perf_counter()
        if i >= 32:
            elapsed.append(1000*(end-start))
        if not torch.isfinite(y).all():
            raise ValueError("Nonfinite inference output")
    return dict(batch=1,warmup=32,repetitions=len(elapsed),median_ms=float(np.median(elapsed)),
                p95_ms=float(np.percentile(elapsed,95)))


def run():
    assert torch.cuda.device_count()==1, "Benchmark on one dedicated GPU"
    torch.set_num_threads(2)
    dest = OUT/"flow_comparison"
    dest.mkdir(exist_ok=True)
    for name in ("A","FM-A","C","FM-C"):
        folder = OUT/name
        finished = json.loads((folder/"completed.json").read_bytes())
        model_file = folder/"best.pt"
        ck = torch.load(model_file, map_location="cpu", weights_only=False, mmap=True)
        cfg = ck["config"]
        method = cfg.get("method","diffusion")
        force = cfg["force_in"]
        assert force==cfg["force_out"] and cfg["start_ms"]==0
        assert cfg["windows_sha"]==digest(OUT/"windows.json") and cfg["stats_sha"]==digest(OUT/"train_stats.json")
        assert ck["epoch"]==finished["best_epoch"]
        codec = Codec(force)
        ds = Paper("validation",force)
        ids = np.arange(len(ds))
        assert len(ids)==30661
        sample_ids = np.random.default_rng(42).choice(len(ds),32,replace=False)
        inputs = []
        for i in sample_ids:
            raw = default_collate([ds[i]])
            inputs.append({k: v.cuda() for k,v in raw.items() if k not in ("action","current")})
        model = Model("dino","unet",sum(ds.values[k][0].size for k in STATE),with_force=force).cuda().eval()
        model.load_state_dict(ck["net"])
        generation = ActionGeneration(method)
        identity = dict(checkpoint_sha=digest(model_file),epoch=ck["epoch"],method=method,
                        windows_sha=cfg["windows_sha"],stats_sha=cfg["stats_sha"],
                        gpu=torch.cuda.get_device_name(),gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                        torch_version=str(torch.__version__))
        ref = json.loads((folder/f"val-{ck['epoch']}.json").read_bytes())
        for calls in (16,8,4):
            path = dest/f"{name}-{calls}.json"
            if path.exists() and json.loads(path.read_bytes())["identity"]==identity:
                continue
            speed = latency(model,codec,generation,inputs,calls)
            # Replay the original even/odd two-rank shard streams sequentially.
            acc = evaluate_shard(ds,ids,model,codec,generation,0,calls)
            acc += evaluate_shard(ds,ids,model,codec,generation,1,calls)
            metrics = physical_metrics(acc,len(ds),force)
            if calls==16:
                np.testing.assert_allclose(metrics["by_step"],ref["by_step"],rtol=.005,atol=.001)
            save(path,dict(identity=identity,calls=calls,latency=speed,validation=metrics))
            print(name,calls,speed,metrics["score_200ms"],flush=True)
        del ds,model,inputs,ck
        torch.cuda.empty_cache()


if __name__=="__main__":
    run()
