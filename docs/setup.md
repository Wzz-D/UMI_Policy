# Workspace setup

Use Linux with Python, Git, FFmpeg, FFprobe, libzstd, Docker with NVIDIA GPU support, and a CUDA-compatible PyTorch image. The reviewed release supplies its own parser under `tools/`. The launcher installs timm 1.0.22, diffusers 0.35.2, and einops 0.8.1 from the existing wheel directory.

The default workspace is the **parent of the checkout**. The checkout can have any name.

```text
workspace/
  UMI_Policy/                       # this checkout
  UMI-FT/PyriteML/                  # upstream conditional U-Net
  datasets/review_r55_bimanual_v2/  # reviewed data and parser
  data_audit/v1/chunks/             # audited sensor messages
  dp_runs/
    weights/vit-b32.bin             # pretrained CLIP weights for training
    wheels/                         # offline dependency wheels
    cache/                          # generated numeric and RGB caches
```

| Variable | Default or purpose |
|---|---|
| `UMI_IMAGE` | CUDA training image name or ID, required to create a container |
| `UMI_WORKSPACE` | Parent of the checkout |
| `UMI_RELEASE`, `UMI_AUDIT` | Reviewed release and audit chunks shown above |
| `UMI_RAW_ROOT` | Optional relocated MCAP root containing the original session hierarchy. Otherwise use the paths recorded in the release. |
| `UMI_RUNS`, `UMI_CACHE` | Run storage and numeric/RGB cache |
| `UMI_CLIP_WEIGHTS`, `UMIFT_ROOT` | CLIP file and UMI-FT checkout |
| `UMI_SWEEP` | Sweep output, defaults to `dp_runs/pnp_sweep_v2` under run storage's default layout |
| `UMI_TRAIN_CONTAINER`, `UMI_SWEEP_CONTAINER` | Docker names, default to `wzz-dp-r55-train` and `wzz-pnp-sweep-v2` |
| `WZZ_GPU` | GPU index for single-GPU training, default 0 |

Set overrides before sourcing the runtime in a fresh shell. Relative storage overrides are resolved under `UMI_WORKSPACE`. Run `python -m wzz_dp.paths` to inspect the resolved values. Point `UMI_RUNS` and `UMI_SWEEP` at existing artifacts to resume a run. For a previous Docker deployment, use a fresh container name for the new layout.

The setup command mounts inputs read-only and writable outputs at the same paths on the host and in Docker. Place external observation files in the checkout or another mounted directory. Direct Python commands such as `python -m wzz_dp.run --help` run from the checkout root in an environment with the training dependencies installed.
