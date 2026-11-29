"""Generate the English matched-epoch, frozen-checkpoint and latency comparison."""
import json
import statistics
from pathlib import Path

ROOT = Path("/runout")
MODELS = ("A","FM-A","C","FM-C")


def read(path):
    return json.loads(path.read_bytes())


def render(root=ROOT):
    dest = root/"flow_comparison"
    dest.mkdir(exist_ok=True)
    histories = {}
    for name in MODELS:
        points = {}
        for path in (root/name).glob("val-*.json"):
            epoch = int(path.stem.split("-")[1])
            if epoch%15==0:
                item=read(path)
                assert item["windows"]==30661
                points[epoch]=item
        histories[name]=points
    lines=[
        "# Paper manipulation with conditional flow matching",
        "",
        "Two paired comparisons use DINOv2, a conditional U-Net and 16 actions from the current anchor. "
        "A and FM-A observe four force channels and predict 26 action values. C and FM-C predict 22 values using vision and proprioception. "
        "All four models use seed 42, the same 212,380 training windows, 30,661 validation windows, 38,870 test windows and training-only statistics.",
        "",
        "Accuracy scores average per-hand position, rotation and joint errors relative to holding the current state. "
        "Lower scores are better. The primary metric is at +0.2 s. The horizon metric covers +0.1 through +1.5 s. "
        "Force errors for force-aware models are reported separately. Paper recordings carry task-level weak labels; these metrics measure offline imitation.",
        "",
        "## Matched training epochs",
        "",
        "| Force | Epoch | Diffusion at 0.2 s | Flow at 0.2 s | Flow minus diffusion | Diffusion horizon | Flow horizon |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    pairs = (("A","FM-A","With force"),("C","FM-C","Without force"))
    for base,flow,label in pairs:
        for ep in sorted(histories[base].keys() & histories[flow].keys()):
            a,b = histories[base][ep],histories[flow][ep]
            x,y = a["score_200ms"],b["score_200ms"]
            lines.append(f"| {label} | {ep} | {x:.4f} | {y:.4f} | {y-x:+.4f} | "
                         f"{a['common_horizon_score']:.4f} | {b['common_horizon_score']:.4f} |")
    lines.extend(["","## Training throughput","",
                  "The mean uses matching completed epochs. Each epoch visits 212,380 windows on two GPUs with "
                  "global batch 128. The trainer clock excludes evaluation and checkpoint writing.",
                  "","| Force | Paired epochs | Diffusion (s/epoch) | Flow (s/epoch) | Flow time saved (%) |",
                  "|---|---:|---:|---:|---:|"])
    for base,flow,label in pairs:
        samples=[]
        for p in (root/flow).glob("epoch-*.json"):
            other=root/base/p.name
            if other.is_file():
                samples.append((read(other)["seconds"],read(p)["seconds"]))
        if samples:
            diffusion,matching=map(statistics.mean,zip(*samples))
            lines.append(f"| {label} | {len(samples)} | {diffusion:.2f} | {matching:.2f} | "
                         f"{100*(1-matching/diffusion):+.2f} |")
    lines.extend(["","## Frozen validation-best checkpoints","",
                  "| Model | Best epoch | Validation at 0.2 s | Test at 0.2 s | Test horizon |",
                  "|---|---:|---:|---:|---:|"])
    test_results={}
    for name in MODELS:
        folder=root/name
        if (folder/"completed.json").is_file():
            receipt=read(folder/"completed.json")
            test=read(folder/"test-final.json")
            assert test["windows"]==38870
            lines.append(f"| {name} | {receipt['best_epoch']} | {receipt['validation']:.4f} | "
                         f"{test['score_200ms']:.4f} | {test['common_horizon_score']:.4f} |")
            test_results[name]=test
        else:
            lines.append(f"| {name} | Training | — | — | — |")
    lines.extend(["","### Test errors at +0.2 s","",
                  "| Model | Wrist | Position (mm) | Rotation (deg) | Joint (deg) | Force (N) |",
                  "|---|---|---:|---:|---:|---:|"])
    for name,test in test_results.items():
        for wrist,vals in zip(("Left","Right"),test["by_step"][1]):
            row=[f"{v:.3f}" for v in vals]
            if len(row)==3:
                row.append("—")
            lines.append(f"| {name} | {wrist} | "+" | ".join(row)+" |")
    lines.extend(["","## Accuracy and latency by number of U-Net calls","",
                  "All entries use the full validation split, the frozen weights selected with 16 calls and the same two evaluation noise streams. "
                  "Batch-one timing includes observation normalization, one visual and force/state encoding, action generation and output denormalization. "
                  "Inputs are resident on the GPU. The GPU is synchronized for each of 128 timed requests following 32 warmups.",
                  "","| Model | Calls | Validation at 0.2 s | Horizon | Median (ms) | P95 (ms) |",
                  "|---|---:|---:|---:|---:|---:|"])
    measured={}
    for name in MODELS:
        for calls in (4,8,16):
            path=dest/f"{name}-{calls}.json"
            if path.exists():
                m=read(path)
                v,l=m["validation"],m["latency"]
                measured[name,calls]=m
                lines.append(f"| {name} | {calls} | {v['score_200ms']:.4f} | {v['common_horizon_score']:.4f} | "
                             f"{l['median_ms']:.2f} | {l['p95_ms']:.2f} |")
    if len(measured)==12 and len(test_results)==4:
        lines.extend(["","## Outcomes",""])
        for base,flow,label in pairs:
            difference=test_results[flow]["score_200ms"]-test_results[base]["score_200ms"]
            full=measured[flow,16]
            lines.append(f"- {label}: the signed change in held-out +0.2 s error from diffusion to flow was {difference:+.4f}.")
            for calls in (4,8):
                short=measured[flow,calls]
                speedup=full["latency"]["median_ms"]/short["latency"]["median_ms"]
                difference=short["validation"]["score_200ms"]-full["validation"]["score_200ms"]
                lines.append(f"- {flow} with {calls} calls delivered {speedup:.2f}× the batch-one inference speed of "
                             f"{flow} with 16 calls, with a signed validation score change of {difference:+.4f}.")
        lines.extend(["","These are single-seed offline results."])
    else:
        lines.extend(["","Results become available as the corresponding training and benchmark stages complete."])
    tmp=dest/"REPORT.tmp"
    tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    tmp.replace(dest/"REPORT.md")


if __name__=="__main__":
    render()
