# Kaggle job: train Stage 1 on GPU. Outputs land in /kaggle/working.
import glob, os, shutil, subprocess, sys

src = glob.glob("/kaggle/input/**/src/train.py", recursive=True)
data = glob.glob("/kaggle/input/**/stage2/train", recursive=True)
assert src and data, f"dataset layout not found: {os.listdir('/kaggle/input')}"
root = os.path.dirname(os.path.dirname(src[0]))
data_dir = os.path.dirname(os.path.dirname(data[0]))
shutil.copytree(os.path.join(root, "src"), "/kaggle/working/src", dirs_exist_ok=True)
os.chdir("/kaggle/working")
for arch in ["efficientnet_b0", "mobilenet_v3_large", "resnet50"]:
    subprocess.run([sys.executable, "-m", "src.train", "--stage", "stage2", "--arch", arch,
                    "--data", data_dir, "--out", "checkpoints", "--epochs", "30", "--batch", "16"], check=True)
shutil.rmtree("/kaggle/working/src")
