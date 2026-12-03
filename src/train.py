"""Train one stage (filter or drought) with transfer learning. Runs on Colab/Kaggle or locally.

Usage:
  python -m src.train --stage stage1 --arch efficientnet_b0 --data data --out checkpoints
  python -m src.train --stage stage2 --arch resnet50
Expects data/<stage>/{train,val,test}/<class>/*.jpg (see tasks/antigravity_data_task.md).
"""
import argparse, json, os, random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.models import ARCHS, build_model
from src.transforms import eval_tf, train_tf


def run_epoch(model, loader, device, crit=None, opt=None, scaler=None):
    """One pass. Trains if opt is given; returns (loss, labels, preds, logits)."""
    model.train(opt is not None)
    total, ys, ps, logits_all = 0.0, [], [], []
    with torch.set_grad_enabled(opt is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = crit(logits, y) if crit else torch.tensor(0.0)
            if opt:
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            total += loss.item() * len(y)
            ys += y.tolist(); ps += logits.argmax(1).tolist(); logits_all.append(logits.float().cpu())
    return total / len(loader.dataset), ys, ps, torch.cat(logits_all)


def fit_temperature(logits, labels):
    """Temperature scaling on validation logits, so softmax confidence is better calibrated."""
    t = torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.05, max_iter=100)
    y = torch.tensor(labels)

    def step():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(logits / t, y)
        loss.backward()
        return loss
    opt.step(step)
    return float(t.detach().clamp(min=0.05))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--head-epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    # Anti-overfitting controls (see reports/fit_report.md).
    ap.add_argument("--lr-ft", type=float, default=1e-4, help="fine-tuning learning rate")
    ap.add_argument("--wd", type=float, default=1e-4, help="AdamW weight decay")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--unfreeze-frac", type=float, default=1.0,
                    help="fraction of backbone parameters (from the top) unfrozen in phase B")
    ap.add_argument("--topdown", action="store_true", help="add vertical flips and 90-degree turns (top-down images)")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = os.path.join(a.data, a.stage)

    size = ARCHS[a.arch][2]
    ds = {s: ImageFolder(os.path.join(root, s), train_tf(size, a.topdown) if s == "train" else eval_tf(size))
          for s in ("train", "val", "test")}
    classes = ds["train"].classes
    assert classes == ds["val"].classes == ds["test"].classes, "class folders differ between splits"
    dl = {s: DataLoader(d, batch_size=a.batch, shuffle=s == "train", num_workers=2, pin_memory=True)
          for s, d in ds.items()}

    model, head, _ = build_model(a.arch, len(classes))
    model.to(device)

    # Class weights against imbalance: inverse frequency in the training split.
    counts = Counter(ds["train"].targets)
    w = torch.tensor([len(ds["train"]) / (len(classes) * counts[i]) for i in range(len(classes))], dtype=torch.float)
    crit = nn.CrossEntropyLoss(weight=w.to(device), label_smoothing=a.label_smoothing)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    os.makedirs(a.out, exist_ok=True)
    ckpt = os.path.join(a.out, f"{a.stage}_{a.arch}.pth")
    best_key, best_f1, bad, history = (-1.0, 0.0), -1.0, 0, []

    for epoch in range(a.epochs):
        if epoch == 0:  # Phase A: freeze backbone, train the new head only.
            for p in model.parameters(): p.requires_grad = False
            for p in head.parameters(): p.requires_grad = True
            opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
        if epoch == a.head_epochs:  # Phase B: unfreeze the top of the backbone, fine-tune with a lower learning rate.
            params = list(model.parameters())
            keep_frozen = int(len(params) * (1 - a.unfreeze_frac))
            for i, p in enumerate(params): p.requires_grad = i >= keep_frozen
            for p in head.parameters(): p.requires_grad = True
            opt = torch.optim.AdamW([p for p in params if p.requires_grad], lr=a.lr_ft, weight_decay=a.wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs - a.head_epochs))

        tr_loss, tys, tps, _ = run_epoch(model, dl["train"], device, crit, opt, scaler)
        va_loss, ys, ps, _ = run_epoch(model, dl["val"], device, crit)
        if epoch >= a.head_epochs: sched.step()
        f1 = f1_score(ys, ps, average="macro")
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss, "val_macro_f1": f1,
                        "train_macro_f1": f1_score(tys, tps, average="macro")})  # train F1 is on augmented images
        print(f"epoch {epoch:02d} train_loss {tr_loss:.4f} val_loss {va_loss:.4f} val_macroF1 {f1:.4f}")

        # Early stopping on validation macro F1; ties (common with a small val set) go to the lower val loss.
        if (f1, -va_loss) > best_key:
            best_key, best_f1, bad = (f1, -va_loss), f1, 0
            torch.save({"arch": a.arch, "classes": classes, "size": size, "state_dict": model.state_dict()}, ckpt)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop"); break

    # Reload best, calibrate on val, evaluate once on test.
    saved = torch.load(ckpt, map_location=device)
    model.load_state_dict(saved["state_dict"])
    _, vy, _, vlog = run_epoch(model, dl["val"], device)
    saved["temperature"] = fit_temperature(vlog, vy)
    torch.save(saved, ckpt)

    _, ys, ps, _ = run_epoch(model, dl["test"], device)
    metrics = {
        "arch": a.arch, "stage": a.stage, "classes": classes, "best_val_macro_f1": best_f1,
        "temperature": saved["temperature"],
        "test_macro_f1": f1_score(ys, ps, average="macro"),
        "test_report": classification_report(ys, ps, target_names=classes, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(ys, ps).tolist(),
        "history": history,
    }
    if a.stage == "stage1":  # Share of non-farm test images wrongly passed to Stage 2.
        ai, ni = classes.index("agricultural"), classes.index("non_agricultural")
        cm = metrics["confusion_matrix"]
        metrics["false_accept_rate"] = cm[ni][ai] / max(1, sum(cm[ni]))
        metrics["false_reject_rate"] = cm[ai][ni] / max(1, sum(cm[ai]))
    if a.stage == "stage2":  # Classes are ordered (none < mild < moderate < severe).
        metrics["quadratic_weighted_kappa"] = cohen_kappa_score(ys, ps, weights="quadratic")
    os.makedirs("reports/metrics", exist_ok=True)
    with open(f"reports/metrics/{a.stage}_{a.arch}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(classification_report(ys, ps, target_names=classes, zero_division=0))


if __name__ == "__main__":
    main()
