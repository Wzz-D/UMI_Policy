"""Render full-training diagnostics from completed metric receipts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(root):
    def read(name):
        return json.loads((root/name).read_bytes())
    epochs=sorted(int(f.stem.split("-")[1]) for f in root.glob("review-*.json"))
    if not epochs:
        return
    best=min(epochs,key=lambda e:read(f"val-{e}.json")["score"])
    final=(root/"test-final.json").exists()
    name="test-final" if final else f"val-{best}"
    metrics=read(name+".json")
    fig,axes=plt.subplots(2,4,figsize=(15,7),constrained_layout=True)
    for h,hand in enumerate(("Left","Right")):
        for i,unit in enumerate(("Position (mm)","Rotation (deg)","Joint (deg)","Force (N)")):
            ax=axes[h,i]
            ax.plot(np.arange(1,16)/10,np.asarray(metrics["by_future_step"])[:,h,i],"o-")
            ax.set(title=hand,ylabel=unit,xlabel="Time from anchor (s)")
    fig.savefig(root/"horizon-errors.png",dpi=130)
    plt.close(fig)
    fig,ax=plt.subplots()
    for split in ["train","val"]:
        ax.plot(epochs,[read(f"{split}-{e}.json")["score"] for e in epochs],"o-",label=split)
    ax.set(xlabel="Epoch",ylabel="Error relative to hold-current")
    ax.legend()
    fig.savefig(root/"review-curves.png",dpi=130)
    plt.close(fig)
    with np.load(root/(name+".npz")) as z:
        target,pred=[z[k].reshape(-1,16,2,13) for k in ("target","pred")]
    fig,axes=plt.subplots(len(target),3,figsize=(12,2.4*len(target)),squeeze=False,constrained_layout=True)
    for i in range(len(target)):
        for col,(ch,scale,label) in enumerate([(2,1000,"Wrist z (mm)"),(9,1,"Joint 0 (deg)"),(11,1,"Force 0 (N)")]):
            ax=axes[i,col]
            for h,hand in enumerate(("Left","Right")):
                color=f"C{h}"
                ax.plot(np.arange(16)/10,target[i,:,h,ch]*scale,color=color,label=hand+" recorded")
                ax.plot(np.arange(16)/10,pred[i,:,h,ch]*scale,"--",color=color,label=hand+" predicted")
            ax.set(ylabel=label,xlabel="Time from anchor (s)")
    axes[0,0].legend(fontsize=7)
    fig.savefig(root/"trajectories.png",dpi=130)
    plt.close(fig)
    first=read("epoch-1.json")
    last=epochs[-1]
    verdict=read(f"review-{last}.json")
    lines=["# Full-data Newton opening policy", "",
           f"Best validation epoch {best}. The {name} evaluation includes {metrics['count']} windows.",
           f"The last formal review was epoch {last}. Early stop: {verdict['stop']}.",
           f"Epoch 1 processed {first['windows_per_second']:.1f} windows/s with peak rank-zero "
           f"allocated GPU memory of {first['peak_memory_gib']:.1f} GiB.",
           "The best checkpoint is best.pt. Per-epoch complete training state is available in last.pt "
           "and previous.pt. Resume from the training checkout with bash training/launch_opening.sh --resume.",
           "", "| Wrist | Position (mm) | Rotation (deg) | Joint (deg) | Force (N) |","|---|---:|---:|---:|---:|"]
    for hand,row in zip(("Left","Right"),metrics["mean"]):
        lines.append("| "+hand+" | "+" | ".join(f"{v:.4f}" for v in row)+" |")
    lines.extend(["","| Future time | Wrist | mm | Rotation deg | Joint deg | N |","|---|---|---:|---:|---:|---:|"])
    for k in (1,5,10,15):
        for hand,row in zip(("Left","Right"),metrics["by_future_step"][k-1]):
            lines.append(f"| +{k/10:.1f} s | {hand} | "+" | ".join(f"{v:.4f}" for v in row)+" |")
    lines.extend(["",f"Combined {name} error relative to holding the current state: {metrics['score']:.4f}.",
                  "Scores below 1.0 improve on the baseline after averaging the eight per-hand error ratios.",
                  "", "## Review history", "",
                  "| Epoch | Clean training subset | Full validation | Stalled reviews | Overfit reviews |",
                  "|---:|---:|---:|---:|---:|"])
    for e in epochs:
        decision=read(f"review-{e}.json")
        lines.append(f"| {e} | {read(f'train-{e}.json')['score']:.4f} | "
                     f"{read(f'val-{e}.json')['score']:.4f} | {decision['stale']} | {decision['worse']} |")
    lines.extend(["","## Best checkpoint by validation acquisition group","","| Group | Error relative to hold-current |","|---|---:|"])
    for group,results in read(f"val-{best}.json")["by_group"].items():
        lines.append(f"| {group} | {results['score']:.4f} |")
    for img in ("review-curves","horizon-errors","trajectories"):
        lines.extend(["",f"![{img}]({img}.png)"])
    (root/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    render(Path("/runout"))
