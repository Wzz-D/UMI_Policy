# UMI Policy

Train bimanual wrist-camera policies to open a bottle or separate the top sheet of a paper stack. The full-data models use a DINOv2 ViT-S/14 image encoder and a conditional 1D U-Net. The paper experiments compare diffusion with flow matching, with and without fingertip force.

| To do this | Start here |
| --- | --- |
| Understand one training window, its coordinate frames, timestamps and labels | [Processing guide and worked example](https://github.com/Wzz-D/UMI_Policy/blob/9aaa8831a0cd24c44a0d653a6c3251bdbfa2b116/PROCESSING.md) |
| Rebuild the Newton release from calibrated recordings | [Preprocessing branch](https://github.com/Wzz-D/UMI_Policy/tree/preprocess) |
| Verify a checkout, read a real sample, then reproduce an experiment | [Reproduction guide](docs/reproduction.md) |
| Inspect the paper model, training loop or action generation | [Training loop](training/paper_train.py) · [Shared model](training/newton_overfit.py) · [DDIM and flow matching](training/paper_generation.py) |

## What the policy learns

A window contains a historical and a current RGB image from each wrist, both hands' poses and two gripper angles per hand. Each hand's pose history and predicted pose sequence use its own current hand frame. The observation also includes the right hand's pose in the left hand frame and the current encoder angles. Force-enabled policies receive 32 readings from each of four fingertip channels.

Each target contains 16 bimanual actions, 100 ms apart. The default starts at the current frame and ends at +1.5 s. For each hand, the target contains position (3), rotation (6), angle changes from the anchor (2) and, in force-enabled experiments, fingertip force in newtons (2). The resulting action shape is `16 × 26` with force or `16 × 22` without it. The action tensor in the preprocessing release always has 26 columns. The trainer selects the columns used by each experiment.

| Experiment | Force input/output | First target | Generator | Global batch |
| --- | --- | --- | --- | ---: |
| Bottle opening, full data | Yes | Current | DDIM | 256 |
| Paper A / FM-A | Yes | Current | DDIM / flow matching | 128 |
| Paper C / FM-C | No | Current | DDIM / flow matching | 128 |
| Paper B / D, historical ablation | Yes / no | +0.1 s | DDIM | 128 |

The paper labels identify the task at recording level. They do not identify individual successful sheet removals. Offline prediction errors measure agreement with demonstrations. Physical task success requires robot trials.

## Reproduce from a clean checkout

Use Linux and Python 3.11 for training. These commands install the source dependencies from the exact revisions used here. Run them in the same shell.

```bash
git clone --branch main https://github.com/Wzz-D/UMI_Policy.git umi-policy
git clone --branch preprocess https://github.com/Wzz-D/UMI_Policy.git umi-preprocess
git -C umi-preprocess checkout --detach 9aaa8831a0cd24c44a0d653a6c3251bdbfa2b116
git clone https://github.com/real-stanford/UMI-FT.git umi-ft
git -C umi-ft checkout --detach 5e4196988149e9c147af74e01066aedc842269bc
cd umi-policy
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 torchvision==0.24.1
python -m pip install -r requirements.txt -e ../umi-preprocess
export PYTHONPATH="$(cd ../umi-ft/PyriteML && pwd)${PYTHONPATH:+:$PYTHONPATH}"
python training/smoke_test.py
```

The CPU check exercises both action widths, the DDIM target and the flow integrator at 4, 8 and 16 calls. It needs no recordings, GPU or model weights. With the Newton release mounted, add `--data /data` to read one real window from each task. For GPU training, obtain the private release and the exact weights listed in the [reproduction guide](docs/reproduction.md). The guide also gives a Docker command for collaborators with access to the original 024 environment.
