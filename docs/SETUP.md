# Setup Guide

How to run the drought-stress demo on a Windows machine, and how to retrain the models.

## 0. Quick start (one command, any computer, including MacBook M1/M2/M3)

Download `setup_and_run.py` from the repo (https://github.com/AditRaj-dev/crop-drought-stress) and run it:

```bash
curl -fsSLO https://raw.githubusercontent.com/AditRaj-dev/crop-drought-stress/main/setup_and_run.py
python3 setup_and_run.py
```

It checks Python, downloads the project to `~/crop-drought-stress`, installs everything into a private `.venv`, checks the models, starts the app and opens the browser. Running it again updates the code and skips anything already installed.

Options: `--dir <folder>` (install location), `--no-run` (set up only), `--port 8502`.

Mac notes:
- Needs Python 3.10 or newer. macOS's built-in `python3` may be 3.9; if the script says so, run `brew install python@3.12` (needs https://brew.sh) and then `python3.12 setup_and_run.py`.
- If macOS asks to install the "command line developer tools" (for `git`), you can cancel: the script then downloads the zip instead.
- The first install downloads about 1 GB (PyTorch). The app runs on the M-series CPU at about 20–30 ms per photo; no GPU needed.

## 1. What you need

- Windows 10/11 with Python 3.10 or newer (`python --version`).
- About 2 GB free disk space (PyTorch + models). The datasets add about 1 GB.
- No GPU needed to run the app. Training uses a free Kaggle GPU.

## 2. Install (once)

Open PowerShell in the project folder (`D:\reeshu`):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt pytest
```

The second-last line installs the CPU version of PyTorch. It is smaller and is enough to run the app.

Check that the install works:

```powershell
.venv\Scripts\python -m pytest tests -q
```

All tests should pass.

## 3. Get the trained models

The app needs two files in `checkpoints\`:

```text
checkpoints\stage1_efficientnet_b0.pth   (farm vs non-farm filter)
checkpoints\stage2_efficientnet_b0.pth   (no stress vs drought stress)
```

If they are already there, skip to step 4. Otherwise download them from Kaggle (step 6).

## 4. Run the app

```powershell
.venv\Scripts\streamlit run app\streamlit_app.py
```

A browser tab opens at http://localhost:8501. Upload a field photo (JPG, PNG or WEBP). The app shows:

- **Rejected:** the photo does not look like farmland.
- **Uncertain:** the model is not confident; try a clearer photo.
- **Result:** no visible stress or visible drought stress, with confidence and class probabilities.

Stop the app with `Ctrl+C` in PowerShell.

To use other models, for example ResNet50:

```powershell
$env:STAGE2_CKPT = "checkpoints\stage2_resnet50.pth"
.venv\Scripts\streamlit run app\streamlit_app.py
```

## 5. Results

Test-set scores for every model are in `reports\metrics\<stage>_<model>.json`:

- `test_macro_f1`: main score.
- `test_report`: precision, recall and F1 for each class.
- `confusion_matrix`: true class (rows) against predicted class (columns).
- Stage 1 only: `false_accept_rate` (non-farm photos let through) and `false_reject_rate` (farm photos rejected).
- `temperature`: calibration value used by the app.

Quote only these numbers. Do not round them up.

## 6. Retrain on Kaggle

Training runs on a free Kaggle GPU. One-time setup:

1. Verify your phone at https://www.kaggle.com/settings (needed for GPU and internet).
2. On the same page, under **API**, create a token. Save it as `C:\Users\<you>\.kaggle\access_token` (or put `kaggle.json` in that folder). Never put it in the project folder or share it.
3. Install the Kaggle tool: `python -m pip install kaggle`.

The data is on Kaggle as two private datasets: `drought-stage1-data` and `drought-stage2-data`. Each contains `data/<stage>/` and `src/`.
The training jobs are `drought-stage1-train` and `drought-stage2-train`. Each trains EfficientNet-B0, MobileNetV3-Large and ResNet50. Their files are in `kaggle\stage1\` and `kaggle\stage2\`.

Start a job:

```powershell
python -m kaggle kernels push -p kaggle\stage1 --accelerator NvidiaTeslaT4
python -m kaggle kernels status <user>/drought-stage1-train
```

The free tier runs one job at a time. Stage 1 takes roughly 30–60 minutes for three models. Stage 2 takes a few minutes.

Download the results into the project:

```powershell
python -m kaggle kernels output <user>/drought-stage1-train -p kaggle_out\stage1
```

Then copy `kaggle_out\stage1\checkpoints\*.pth` to `checkpoints\` and `kaggle_out\stage1\reports\metrics\*.json` to `reports\metrics\`. Do the same for stage 2.

To train locally instead (slow without an NVIDIA GPU):

```powershell
.venv\Scripts\python -m src.train --stage stage1 --arch efficientnet_b0
```

## 7. Deploy to Streamlit Community Cloud (free, public)

Code repo: https://github.com/AditRaj-dev/crop-drought-stress (public). It holds the code and the two deployed models, but not the datasets: their licences do not allow redistribution.

One-time deploy:
1. Go to https://share.streamlit.io and choose **Continue with GitHub**. Sign in as **AditRaj-dev**.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository `AditRaj-dev/crop-drought-stress`, branch `main`, main file `app/streamlit_app.py`.
4. Optional: set the app URL, e.g. `crop-drought-stress`.
5. Click **Deploy**. The first build takes about 5 minutes; it installs CPU PyTorch from `requirements.txt`.

Updates: push to `main` and the app redeploys by itself.

Notes:
- The free app sleeps after a few days without visitors. Waking it takes about a minute, so open it before a demo.
- The first line of `requirements.txt` points pip at the CPU-only PyTorch index. This keeps the install small enough for the free server.
- `.gitignore` is a whitelist: only the files it names are published. Check `git status` before pushing anything new.

## 7a. Alternative: Hugging Face Spaces (needs Hugging Face PRO)

Hugging Face now runs Docker and Gradio Spaces only for PRO accounts. The files below are kept in case you upgrade.

One-time setup:
1. Make a free account at https://huggingface.co.
2. Install the CLI and log in: `hf auth login` (create a **write** token at https://huggingface.co/settings/tokens).

Deploy or update (from the project root, in Git Bash):

```bash
bash deploy/deploy_space.sh ar052/crop-drought-check
```

The script:
1. Checks that both `.pth` files are in `checkpoints\`.
2. Copies `app\`, `src\`, `requirements.txt`, the two models and the files in `deploy\hf_space\` into a temporary folder.
3. Creates the Space (public, Docker) if it does not exist, and uploads the folder.

The Space then builds by itself, in about 5–10 minutes. Follow the build with:

```bash
hf spaces logs ar052/crop-drought-check --build --follow
```

How it is built (`deploy\hf_space\`):
- `Dockerfile`: Python 3.11, CPU PyTorch, then `requirements.txt`. It runs Streamlit on port 7860 as user 1000, as Spaces requires.
- `README.md`: the Space settings header (`sdk: docker`, `app_port: 7860`).

Notes:
- A free Space sleeps after about 48 hours without visitors. The first visit then takes 1–2 minutes to wake it. Open the link a few minutes before a demo.
- XSRF protection is turned off because Spaces show the app inside a frame, which blocks Streamlit uploads otherwise. The app stores nothing and has no login, so this is acceptable here.
- To take the Space down: `hf repos settings ar052/crop-drought-check --type space --private`, or delete it on the website.

## 8. Data

- `data\stage1\` and `data\stage2\`: images in `train\`, `val\` and `test\` folders, one subfolder per class.
- `data\manifest.csv`: source, licence, split and group for every image.
- `data\audit_report.md`: sources, licences, counts, and the duplicates removed.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `Model files not found` in the app | Put both `.pth` files in `checkpoints\` (step 3). |
| `ModuleNotFoundError: torchvision` | Use `.venv\Scripts\python`, not the system Python, or repeat step 2. |
| Kaggle `Temporary failure in name resolution` | Phone not verified, so the job has no internet. |
| Kaggle `Maximum batch ... session count` | Another job is still running. Wait, then push again. |
| Kaggle `403 Forbidden` | Token missing or expired. Create a new one (step 6). |
| Space shows "Building" for a long time | Normal for the first build (5–10 min). Check `hf spaces logs ... --build`. |
| Space upload button gives a 403 error | Make sure the Dockerfile still has `--server.enableXsrfProtection=false`. |
