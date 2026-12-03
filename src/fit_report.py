"""Over/underfitting report: score every model on train, val and test; plot loss curves.

Usage: python -m src.fit_report   ->  reports/fit_report.md, reports/figures/curves_<stage>_<arch>.png
Train images use the deterministic eval transform, so all three splits are scored the same way.
"""
import glob
import json
import os

import matplotlib
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.models import build_model
from src.transforms import eval_tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@torch.no_grad()
def score(model, root, size):
    ds = ImageFolder(root, eval_tf(size))
    ys, ps = [], []
    for x, y in DataLoader(ds, batch_size=64, num_workers=0):
        ps += model(x).argmax(1).tolist()
        ys += y.tolist()
    return f1_score(ys, ps, average="macro"), accuracy_score(ys, ps)


def verdict(tr, va, te):
    gap = tr - min(va, te)
    if tr < 0.85:
        return "underfit (low train score)"
    if gap > 0.05:
        return f"overfit (train-test gap {gap:.3f})"
    if gap > 0.02:
        return f"mild overfit (gap {gap:.3f})"
    return "good fit"


def plot(name, hist):
    ep = [h["epoch"] for h in hist]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
    a.plot(ep, [h["train_loss"] for h in hist], label="train loss")
    a.plot(ep, [h["val_loss"] for h in hist], label="val loss")
    a.set_xlabel("epoch"); a.legend(); a.set_title("Loss")
    b.plot(ep, [h["val_macro_f1"] for h in hist], color="tab:green")
    best = max(hist, key=lambda h: (h["val_macro_f1"], -h["val_loss"]))["epoch"]
    b.axvline(best, ls="--", color="grey", label=f"best epoch {best}")
    b.set_xlabel("epoch"); b.set_title("Val macro F1"); b.legend()
    fig.suptitle(name); fig.tight_layout()
    fig.savefig(f"reports/figures/curves_{name}.png", dpi=110); plt.close(fig)


def main():
    torch.set_num_threads(os.cpu_count() or 2)
    os.makedirs("reports/figures", exist_ok=True)
    rows = []
    for ckpt in sorted(glob.glob("checkpoints/stage*_*.pth")):
        name = os.path.basename(ckpt)[:-4]
        stage = name.split("_")[0]
        c = torch.load(ckpt, map_location="cpu")
        model, _, _ = build_model(c["arch"], len(c["classes"]), pretrained=False)
        model.load_state_dict(c["state_dict"]); model.eval()
        root = os.environ.get(f"{stage.upper()}_DATA", f"data/{stage}")  # override to match the trained data
        f = {s: score(model, f"{root}/{s}", c["size"]) for s in ("train", "val", "test")}
        hist = json.load(open(f"reports/metrics/{name}.json"))["history"]
        plot(name, hist)
        best = max(hist, key=lambda h: (h["val_macro_f1"], -h["val_loss"]))  # same rule as training
        rows.append((stage, c["arch"], f["train"][0], f["val"][0], f["test"][0],
                     best["train_loss"], best["val_loss"], best["epoch"], len(hist),
                     verdict(f["train"][0], f["val"][0], f["test"][0])))
        print(rows[-1])

    lines = ["# Over/underfitting report", "",
             "Macro F1 on each split (train scored without augmentation). Losses are at the best epoch.", "",
             "| Stage | Model | Train F1 | Val F1 | Test F1 | Train loss | Val loss | Best / last epoch | Verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {s} | {a} | {tr:.3f} | {va:.3f} | {te:.3f} | {tl:.3f} | {vl:.3f} | {be} / {n - 1} | {v} |"
              for s, a, tr, va, te, tl, vl, be, n, v in rows]
    lines += ["", "Curves: `reports/figures/curves_<stage>_<model>.png`."]
    open("reports/fit_report.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
