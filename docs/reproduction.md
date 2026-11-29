# Reproduce the Newton policy experiments

Start with the [checkout and CPU smoke test](../README.md#reproduce-from-a-clean-checkout). Run the commands below from the training repository root. Use a separate output directory for the paper experiments, the full opening experiment and the opening overfit check. All paper arms in one comparison share a single cache and output root.

## 1. Obtain the inputs

| Container path | Contents and source on 024 | When needed |
| --- | --- | --- |
| `/data` | Published `newton-caps-paper-v1` release at `/mnt/local_data/Wzz/new-runs/newton-caps-paper-v1-8Cdtmptj`. It includes `index.json`, `plan.json`, `train_stats.json`, `numeric/` and `rgb/`. | Reading real samples and all training |
| Paths in `config/024.json` on the preprocessing branch | Calibrated raw MCAP chunks and session audits under `/mnt/local_data/Wzz/data`. Each batch has sibling `raw/` and `audit/` directories. | Building the paired paper cache needs both batches. Opening uses the published release directly. |
| `/dino/vit_small_patch14_dinov2.lvd142m.safetensors` | DINOv2 ViT-S/14 weights in `/mnt/local_data/Wzz/new-runs/qleap/cache/weights` | All DINOv2 experiments |
| `/weights/vit-b32.bin` | CLIP ViT-B/32 weights in `/root/Wzz/dp_runs/weights` | CLIP overfit runs only |
| `/runout` | A writable experiment directory on local NVMe | Cache, checkpoints, metrics and reports |

Ask the dataset owner for read access to the release, raw batches or an already built paper cache, and the indicated weight files. To reuse a paper cache, copy `cache/`, `windows.json` and `train_stats.json` together into a fresh paper output directory. The frozen input fingerprints below identify the experiment even if the host storage paths change.

### Use the existing runtime on 024

This is an alternative to creating the Python environment in the README. Clone both project branches and UMI-FT as shown there. Start from the `umi-policy` checkout. The following example opens a shell for a paper experiment. Set `GPU_IDS` to two GPUs allocated to your job. For full opening, use eight GPUs and a separate new output directory.

```bash
GPU_IDS=0,1
RUN_DIR=$(mktemp -d /mnt/local_data/Wzz/new-runs/paper-reproduction-XXXXXXXX)
IMAGE=sha256:dac37be233ee8ea96b2fc4ee94d1f6f0e5e065db949b141d7cd53bac88805053
docker run --rm -it --gpus "\"device=${GPU_IDS}\"" --ipc=host \
  -v "$PWD:/policy:ro" -w /policy \
  -v "$(realpath ../umi-preprocess):/reader:ro" \
  -v "$(realpath ../umi-ft/PyriteML):/upstream:ro" \
  -v /mnt/local_data/Wzz/new-runs/qleap/paper_head_20261128/deps:/deps:ro \
  -v /mnt/local_data/Wzz/new-runs/newton-caps-paper-v1-8Cdtmptj:/data:ro \
  -v /mnt/local_data/Wzz/data:/mnt/local_data/Wzz/data:ro \
  -v /mnt/local_data/Wzz/new-runs/qleap/cache/weights:/dino:ro \
  -v /root/Wzz/dp_runs/weights:/weights:ro -v "$RUN_DIR:/runout" \
  -e PYTHONPATH=/reader:/deps:/upstream -e NEWTON_CONFIG=/reader/config/024.json \
  -e NEWTON_OUTPUT=/runout -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -e PATH=/opt/envs/depth/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  --entrypoint /bin/bash "$IMAGE"
```

On another Linux host, install [the measured Python versions](../requirements.txt), provide the same input and output mount paths, and set `PYTHONPATH` to the upstream `PyriteML` directory. Set `NEWTON_CONFIG` to a copy of the preprocessing configuration with that host's audit paths and `NEWTON_OUTPUT=/runout` before running `paper_pairs.py`. The raw MCAP decoder uses the system Zstandard shared library. Full raw-to-release preprocessing also needs the reviewed catalog, reference data and FFmpeg described in the [processing guide](https://github.com/Wzz-D/UMI_Policy/blob/9aaa8831a0cd24c44a0d653a6c3251bdbfa2b116/PROCESSING.md).

```bash
sha256sum -c checksums/release.sha256
sha256sum -c checksums/dino.sha256
python training/smoke_test.py --data /data
```

Expect 95,431 opening and 213,343 paper training windows in the reader. Resolve any fingerprint mismatch before comparing a run against the reference. For CLIP, also run `sha256sum -c checksums/clip.sha256`.

## 2. Train paper separation

Build the paired cache once, before launching multiple arms. This reads a real +1.6 s target so the historical B/D horizon and the current A/C horizon use identical windows. Skip the first two commands when reusing the frozen paper cache.

```bash
export NEWTON_OUTPUT=/runout
python training/paper_pairs.py
python training/paper_train.py stats
sha256sum -c checksums/paper-cache.sha256
```

| Stage | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Paper windows in the Newton release | 213,343 | 30,859 | 39,090 |
| Shared paper comparison windows | 212,380 | 30,661 | 38,870 |

The trainer fits numeric statistics to the retained training windows. Action statistics use the shared future targets at +0.1 through +1.5 s. The cache contains clean images. Training applies a 212-pixel crop resized to 224, brightness/contrast/saturation in [0.9, 1.1], and Gaussian noise with standard deviation 2/255 at 50% probability per wrist. The two frames of a wrist share crop, color and the decision to add noise. Noise values vary by frame. Validation and test use the full clean views.

Run one arm per allocated GPU pair. These commands work sequentially in a two-GPU container. For parallel jobs, open separate containers with disjoint GPU pairs and the same paper `RUN_DIR`.

```bash
paper() { python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 training/paper_train.py "$@"; }
paper A
paper C
for arm in A C; do
  paper "$arm" --method flow_matching --preflight save || exit 1
  paper "$arm" --method flow_matching --preflight reload || exit 1
  paper "$arm" --method flow_matching || exit 1
done
```

A and FM-A read and predict force. C and FM-C drop force from both sides. `paper B` and `paper D` reproduce the historical +0.1 s action-start ablation. All arms use seed 42, two GPUs, global batch 128, BF16, a five-epoch warmup and cosine decay over at most 150 epochs. Peak learning rates are 4.61880215e-4 for the policy and 2.30940108e-5 for vision. Flow matching learns the velocity from Gaussian noise to the normalized action. Evaluation integrates in FP32 with 16 Euler calls. The diffusion control uses a 50-timestep training schedule and 16 DDIM calls for evaluation.

Each arm has its own directory under `/runout`. Reissuing the same training command resumes from `last.pt` after checking the configuration and the window/statistics hashes. Epoch 1 checks 512 validation windows. Every 15 epochs the trainer evaluates the full validation set. Lower `score_200ms` is better. It averages both hands' position, rotation and joint errors at +0.2 s after division by the hold-current baseline. The reports also retain all 15 future offsets and force errors for force-enabled arms. `best.pt` is selected on validation. Its final test metrics are in `test-final.json`.

After A, C, FM-A and FM-C have each written `completed.json`, expose one dedicated idle GPU, mount the same paper output root and run:

```bash
bash training/launch_paper_flow_benchmark.sh
```

Read `/runout/flow_comparison/REPORT.md` for matched-epoch and best-weight accuracy, plus median/P95 batch-one latency and validation error at 4, 8 and 16 calls. The latency measurement warms up 32 times and times 128 synchronized predictions per setting.

## 3. Train bottle opening

For a short data/model wiring check, use a separate output root and one visible GPU. The selector chooses 64 confirmed training windows, 16 from each of four collection groups. Run all four combinations to generate the comparison report.

```bash
python training/newton_overfit.py select
for vision in clip dino; do
  for decoder in unet transformer; do
    python training/newton_overfit.py train --vision "$vision" --decoder "$decoder" || exit 1
  done
done
python training/newton_overfit_report.py /runout
```

For the full DINOv2 + U-Net opening experiment, mount a new output root and eight GPUs:

```bash
python training/opening_cache.py train validation test
bash training/launch_opening.sh
# After an interruption in this same run directory:
# bash training/launch_opening.sh --resume
```

The cache builder compares decoded pixels and numeric fields against the release reader for the first retained row in each session. Expect 95,431 / 4,429 / 4,044 windows. The full trainer uses global batch 256 and peak policy/vision learning rates of 4e-4 / 2e-5. The launcher checks distributed training and checkpoint reload, with a smaller per-GPU microbatch if needed. Metrics and trajectories appear under `/runout`; see `REPORT.md`, `best.pt` and `test-final.json`.
