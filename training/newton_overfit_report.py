"""Write training curves, trajectory overlays and the four-policy fit report."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def report(root):
    runs = sorted(f.parent for f in root.glob("*/best.json"))
    units = ("Position (mm)", "Rotation (deg)", "Joint (deg)", "Force (N)")
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True)
    summary = ["# Opening policy memorization experiment", "",
               "All models use the same 64 training windows. Metrics average the 15 future actions.",
               "Each row describes the checkpoint with the smallest worst threshold ratio.",
               "Pass limits for each wrist mean are 1 mm, 1 degree, 1 degree and 0.1 N. "
               "The 90th percentile over window means must also stay within twice those values.",
               "Rotation uses the angular distance between rotation matrices. Joint and force errors "
               "are averaged over both fingers. All evaluations generate trajectories from fixed initial noise.", "",
               "| Model | Last epoch | Best epoch | Wrist | mm | Rotation deg | Joint deg | Force N | Pass |",
               "|---|---:|---:|---|---:|---:|---:|---:|---|"]
    entries = json.loads((root/"windows.json").read_bytes())
    for path in runs:
        rows = [json.loads(line) for line in (path/"history.jsonl").read_text().splitlines() if line]
        measured = [row for row in rows if "mean" in row]
        best = json.loads((path/"best.json").read_bytes())
        for h, hand in enumerate(("Left","Right")):
            values = " | ".join(f"{v:.3f}" for v in best["mean"][h])
            summary.append(f"| {path.name} | {rows[-1]['epoch']} | {best['epoch']} | {hand} | {values} | {best['passed']} |")
            for k, unit in enumerate(units):
                ax = axes[h,k]
                ax.plot([r["epoch"] for r in measured], [r["mean"][h][k] for r in measured], label=path.name)
                ax.set(xlabel="Epoch", ylabel=unit, title=hand)
        with np.load(path/"predictions.npz") as archive:
            pred, target = [archive[key].reshape(64,16,2,13) for key in ("pred","target")]
        time = np.arange(16)/10
        figure, grid = plt.subplots(4,4,figsize=(14,10),constrained_layout=True)
        for row, index in enumerate((8,24,40,56)):
            for col,(channel,label) in enumerate(((2,"Wrist z (mm)"),(9,"Joint 0 (deg)"),(11,"Force 0 (N)"),(12,"Force 1 (N)"))):
                ax = grid[row,col]
                factor = 1000 if channel==2 else 1
                for h,color in enumerate(("tab:blue","tab:orange")):
                    hand = ("Left","Right")[h]
                    ax.plot(time,target[index,:,h,channel]*factor,color=color,label=hand+" target")
                    ax.plot(time,pred[index,:,h,channel]*factor,"--",color=color,label=hand+" predicted")
                if row==0: ax.set_title(label)
                if col==0: ax.set_ylabel(entries[index]["session"].split("/")[0])
                if row==3: ax.set_xlabel("Time from anchor (s)")
        grid[0,0].legend(fontsize=7)
        figure.suptitle(f"{path.name} at epoch {best['epoch']}")
        figure.savefig(path/"trajectories.png",dpi=130)
        plt.close(figure)
    summary.extend(["", "![Physical errors by epoch](learning_curves.png)", "",
                    "## Predicted and recorded trajectories", ""])
    for path in runs:
        summary.append(f"- [{path.name}]({path.name}/trajectories.png)")
    axes[0,0].legend(fontsize=7)
    fig.savefig(root/"learning_curves.png",dpi=140)
    plt.close(fig)
    (root/"REPORT.md").write_text("\n".join(summary)+"\n", encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    report(parser.parse_args().root)
