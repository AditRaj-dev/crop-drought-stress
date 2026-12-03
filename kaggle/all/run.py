# Kaggle job: retrain both stages with anti-overfitting settings. Outputs land in /kaggle/working.
import glob, os, shutil, subprocess, sys

src = glob.glob("/kaggle/input/**/src/train.py", recursive=True)
assert src, f"src not found: {os.listdir('/kaggle/input')}"
shutil.copytree(os.path.dirname(src[0]), "/kaggle/working/src", dirs_exist_ok=True)
os.chdir("/kaggle/working")


def data_root(stage):
    hit = glob.glob(f"/kaggle/input/**/{stage}/train", recursive=True)
    assert hit, f"{stage} data not found"
    return os.path.dirname(os.path.dirname(hit[0]))


COMMON = ["--label-smoothing", "0.1", "--patience", "6"]
RUNS = {
    "stage1": COMMON + ["--epochs", "15", "--unfreeze-frac", "0.5", "--wd", "0.01"],
    # Small data: train fewer layers, regularise harder, use top-down augmentation.
    "stage2": COMMON + ["--epochs", "40", "--batch", "16", "--unfreeze-frac", "0.3", "--wd", "0.05",
                        "--lr-ft", "5e-5", "--topdown"],
}
for stage, extra in RUNS.items():
    for arch in ["efficientnet_b0", "mobilenet_v3_large", "resnet50"]:
        subprocess.run([sys.executable, "-m", "src.train", "--stage", stage, "--arch", arch,
                        "--data", data_root(stage), "--out", "checkpoints", *extra], check=True)
shutil.rmtree("/kaggle/working/src")
