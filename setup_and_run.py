#!/usr/bin/env python3
"""One-step setup and launch for the crop drought-stress app.

Works on macOS (Apple Silicon M1/M2/M3 and Intel), Linux and Windows. Uses only the Python standard
library, so it runs before anything is installed.

    python3 setup_and_run.py                 # download/update, install, check, start the app
    python3 setup_and_run.py --dir ~/apps    # choose where the project goes (default: ~/crop-drought-stress)
    python3 setup_and_run.py --no-run        # set up and check only
    python3 setup_and_run.py --port 8502     # use another port

What it does:
1. Checks Python (3.10+ needed).
2. Gets the code from GitHub: `git clone` / `git pull` if git exists, otherwise downloads the zip.
3. Creates a virtual environment (.venv) inside the project, so nothing is installed system-wide.
4. Installs the dependencies only if they are missing or broken, then verifies them.
5. Checks both model files and loads them once.
6. Starts the Streamlit app and opens the browser.
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import venv
import webbrowser
import zipfile
from pathlib import Path

REPO = "AditRaj-dev/crop-drought-stress"
BRANCH = "main"
MODELS = ["checkpoints/stage1_efficientnet_b0.pth", "checkpoints/stage2_efficientnet_b0.pth"]
CHECK_IMPORTS = "import torch, torchvision, streamlit, sklearn, PIL, numpy"


def step(msg):
    print(f"\n==> {msg}", flush=True)


def fail(msg):
    sys.exit(f"\nERROR: {msg}")


def run(cmd, **kw):
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def check_python():
    step(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    if sys.version_info < (3, 10):
        hint = ("Install a newer Python: `brew install python@3.12` (https://brew.sh), "
                "or download it from https://www.python.org/downloads/macos/, then run this script with `python3.12`."
                if sys.platform == "darwin" else "Install Python 3.10 or newer from https://www.python.org.")
        fail(f"Python 3.10+ is required, this is {platform.python_version()}. {hint}")
    if sys.platform == "darwin" and platform.machine() == "x86_64" and "ARM64" in platform.version():
        print("    Note: this Python runs under Rosetta (Intel emulation). It works, but a native "
              "arm64 Python (e.g. from Homebrew) is faster on Apple Silicon.")


def download_zip(dest: Path):
    url = f"https://github.com/{REPO}/archive/refs/heads/{BRANCH}.zip"
    tmp = Path(tempfile.mkdtemp())
    zpath = tmp / "repo.zip"
    print(f"    Downloading {url}")
    if shutil.which("curl"):  # macOS python.org builds often lack SSL certificates; system curl has them
        run(["curl", "-fsSL", "-o", zpath, url])
    else:
        urllib.request.urlretrieve(url, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(tmp)
    src = tmp / f"{REPO.split('/')[1]}-{BRANCH}"
    if dest.exists():  # keep the user's .venv; replace everything else with the new version
        for item in dest.iterdir():
            if item.name != ".venv":
                shutil.rmtree(item) if item.is_dir() else item.unlink()
    dest.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        shutil.move(str(item), dest / item.name)
    shutil.rmtree(tmp, ignore_errors=True)


def get_code(dest: Path):
    step(f"Getting the project into {dest}")
    git = shutil.which("git")
    if (dest / ".git").exists() and git:
        run([git, "-C", dest, "pull", "--ff-only"])
    elif git and not dest.exists():
        try:
            run([git, "clone", "--depth", "1", "-b", BRANCH, f"https://github.com/{REPO}.git", dest])
        except subprocess.CalledProcessError:
            # On a Mac without the developer tools, `git` is a stub that asks to install them.
            print("    git clone failed; downloading the zip instead.")
            shutil.rmtree(dest, ignore_errors=True)
            download_zip(dest)
    else:
        download_zip(dest)


def venv_python(dest: Path) -> Path:
    return dest / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def install_requirements(dest: Path, py: Path):
    req = dest / "requirements.txt"
    plain = [l for l in req.read_text().splitlines() if not l.startswith("--extra-index-url")]
    plain_req = dest / ".venv" / "requirements-pypi.txt"
    plain_req.write_text("\n".join(plain) + "\n")
    # macOS PyPI wheels are already CPU/Apple-GPU builds, so the PyTorch CPU index is not needed there.
    if sys.platform == "darwin":
        run([py, "-m", "pip", "install", "-q", "-r", plain_req], cwd=dest)
        return
    try:
        run([py, "-m", "pip", "install", "-q", "-r", req], cwd=dest)
    except subprocess.CalledProcessError:
        print("    PyTorch CPU index unreachable; retrying with PyPI only (larger download).")
        run([py, "-m", "pip", "install", "-q", "-r", plain_req], cwd=dest)


def setup_env(dest: Path) -> Path:
    py = venv_python(dest)
    if not py.exists():
        step("Creating virtual environment (.venv)")
        venv.EnvBuilder(with_pip=True).create(dest / ".venv")
    step("Checking dependencies")
    ok = subprocess.run([py, "-c", CHECK_IMPORTS], capture_output=True).returncode == 0
    if ok:
        print("    Already installed.")
    else:
        print("    Installing (first time: a few minutes, about 1 GB)...")
        run([py, "-m", "pip", "install", "--upgrade", "pip", "-q"])
        install_requirements(dest, py)
    check = subprocess.run([py, "-c", CHECK_IMPORTS + "; print(torch.__version__, streamlit.__version__)"],
                           capture_output=True, text=True)
    if check.returncode != 0:
        fail(f"Dependencies did not import:\n{check.stderr.strip()}")
    torch_v, st_v = check.stdout.split()
    print(f"    torch {torch_v}, streamlit {st_v}")
    broken = subprocess.run([py, "-m", "pip", "check"], capture_output=True, text=True)
    if broken.returncode != 0:
        print(f"    Warning from pip check:\n{broken.stdout.strip()}")
    return py


def check_models(dest: Path, py: Path):
    step("Checking the trained models")
    for m in MODELS:
        p = dest / m
        if not p.exists():
            fail(f"Missing {m}. Re-download the project or see docs/SETUP.md (step 3).")
        if p.stat().st_size < 1_000_000:  # a text pointer instead of real weights
            fail(f"{m} is only {p.stat().st_size} bytes, so it is not a real model file.")
    load = ("from src.inference import Pipeline; from PIL import Image; "
            f"p = Pipeline('{MODELS[0]}', '{MODELS[1]}'); "
            "r = p.predict(Image.new('RGB', (300, 300), 'grey')); print(r['status'])")
    res = subprocess.run([py, "-c", load], cwd=dest, capture_output=True, text=True)
    if res.returncode != 0:
        fail(f"Models failed to load:\n{res.stderr.strip()[-1500:]}")
    print(f"    Both models load and run (test image -> {res.stdout.strip()}).")


def start_app(dest: Path, py: Path, port: int):
    url = f"http://localhost:{port}"
    step(f"Starting the app at {url}  (press Ctrl+C to stop)")
    # Headless skips Streamlit's first-run email prompt, which would otherwise wait on the terminal.
    proc = subprocess.Popen([str(py), "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port", str(port),
                             "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=dest)
    try:
        for _ in range(60):  # wait up to 60 s for the server
            try:
                urllib.request.urlopen(f"{url}/_stcore/health", timeout=1)
                webbrowser.open(url)
                break
            except OSError:
                if proc.poll() is not None:
                    fail("The app exited during startup; see the messages above.")
                time.sleep(1)
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        print("\nStopped.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(Path.home() / "crop-drought-stress"), help="install folder")
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--no-run", action="store_true", help="set up and check, but do not start the app")
    a = ap.parse_args()
    dest = Path(a.dir).expanduser().resolve()

    check_python()
    get_code(dest)
    py = setup_env(dest)
    check_models(dest, py)
    if a.no_run:
        step(f"Ready. Start later with:\n    cd {dest}\n    {py} -m streamlit run app/streamlit_app.py")
    else:
        start_app(dest, py, a.port)


if __name__ == "__main__":
    main()
