"""Benchmark every trained model: test scores (from training), size, and CPU speed.

Usage: python -m src.benchmark   ->  writes reports/benchmarks.md
"""
import glob
import json
import os
import time

import torch

from src.models import build_model

RUNS = 30


def cpu_latency_ms(model, size):
    x = torch.randn(1, 3, size, size)
    with torch.no_grad():
        for _ in range(5):  # warm-up
            model(x)
        t = time.perf_counter()
        for _ in range(RUNS):
            model(x)
    return (time.perf_counter() - t) / RUNS * 1000


def main():
    torch.set_num_threads(2)  # same as the free Streamlit Cloud server
    rows = []
    for ckpt in sorted(glob.glob("checkpoints/stage*_*.pth")):
        c = torch.load(ckpt, map_location="cpu")
        model, _, _ = build_model(c["arch"], len(c["classes"]), pretrained=False)
        model.load_state_dict(c["state_dict"])
        model.eval()
        name = os.path.basename(ckpt)[:-4]
        m = json.load(open(f"reports/metrics/{name}.json"))
        r = m["test_report"]
        extra = (f"false-accept {m['false_accept_rate']:.1%}, false-reject {m['false_reject_rate']:.1%}"
                 if "false_accept_rate" in m else
                 f"drought recall {r[c['classes'][1]]['recall']:.3f}, precision {r[c['classes'][1]]['precision']:.3f}")
        rows.append((name.split("_")[0], c["arch"], m["test_macro_f1"], r["accuracy"], extra,
                     sum(p.numel() for p in model.parameters()) / 1e6, os.path.getsize(ckpt) / 1e6,
                     cpu_latency_ms(model, c["size"])))

    lines = ["# Model benchmarks", "",
             f"Test scores come from the held-out test sets (`reports/metrics/`). Speed: one 224 px image, "
             f"CPU, 2 threads, mean of {RUNS} runs on this machine.", "",
             "| Stage | Model | Test macro F1 | Accuracy | Key rates | Params (M) | File (MB) | CPU ms/image |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {s} | {a} | {f1:.3f} | {acc:.3f} | {e} | {p:.1f} | {mb:.0f} | {ms:.0f} |"
              for s, a, f1, acc, e, p, mb, ms in rows]
    os.makedirs("reports", exist_ok=True)
    open("reports/benchmarks.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
