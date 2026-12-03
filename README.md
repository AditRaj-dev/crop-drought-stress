# Image-Based Agricultural Drought-Stress Classification

A two-stage deep-learning system. It takes an RGB photo (phone or drone), checks that it shows farmland, then estimates visible crop drought stress in four levels.

Full design: [`agricultural_drought_image_classification_blueprint.md`](agricultural_drought_image_classification_blueprint.md).
Viva preparation: [`docs/viva_questions.md`](docs/viva_questions.md).
Install, run, retrain and deploy: [`docs/SETUP.md`](docs/SETUP.md).
Benchmarks, real-world photo tests and screenshots: [`docs/RESULTS.md`](docs/RESULTS.md).

## How it works

```text
Photo -> validate (readable, EXIF rotation fixed, RGB)
      -> Stage 1: agricultural vs non-agricultural (reject / uncertain / accept)
      -> Stage 2: no stress / mild / moderate / severe (or "uncertain" if confidence is low)
      -> result + confidence + limitation notice
```

Both stages fine-tune an ImageNet-pretrained CNN (default EfficientNet-B0; ResNet50 and MobileNetV3-Large for comparison).

## Project layout

```text
src/models.py        backbone factory (EfficientNet-B0/B3, ResNet50, MobileNetV3-Large)
src/transforms.py    preprocessing and augmentation
src/train.py         training, early stopping, calibration, test evaluation (both stages)
src/inference.py     two-stage prediction with thresholds
app/streamlit_app.py web interface
data/                datasets (built per tasks/antigravity_data_task.md)
checkpoints/         trained models (.pth)
reports/metrics/     JSON metrics per run
```

## Setup

```sh
pip install -r requirements.txt
```

## Train (Colab or Kaggle, GPU)

Upload the project folder and `data/`, then run:

```sh
python -m src.train --stage stage1 --arch efficientnet_b0
python -m src.train --stage stage2 --arch efficientnet_b0
# comparisons
python -m src.train --stage stage2 --arch resnet50
python -m src.train --stage stage2 --arch mobilenet_v3_large
```

Each run saves `checkpoints/<stage>_<arch>.pth` and `reports/metrics/<stage>_<arch>.json`.
Download the checkpoints to `checkpoints/` on your machine.

## Run the web app

```sh
streamlit run app/streamlit_app.py
```

To use other checkpoints, set `STAGE1_CKPT` and `STAGE2_CKPT`.

## Results

Fill in only from `reports/metrics/*.json` after training. Do not invent numbers.

Held-out test sets. Stage 1: 1,570 images (farm images include PlantStress, so the filter accepts the Stage 2 crop setting). Stage 2: 40 images (24 no stress, 16 drought), so a single error moves F1 by about 3 points.

| Stage | Model | Test macro F1 | Other |
|---|---|---|---|
| 1 | EfficientNet-B0 (deployed) | 0.991 | false-accept 0.4%, false-reject 1.3% |
| 1 | MobileNetV3-Large | 0.997 | false-accept 0.4%, false-reject 0.2% |
| 1 | ResNet50 | 0.994 | false-accept 0.7%, false-reject 0.6% |
| 2 | EfficientNet-B0 (deployed) | 1.000 | 0 errors of 40 |
| 2 | MobileNetV3-Large | 0.974 | drought recall 0.938, precision 1.000 (1 error) |
| 2 | ResNet50 | 0.974 | drought recall 0.938, precision 1.000 (1 error) |

Version 2 models (label smoothing, partial fine-tuning, stronger weight decay, top-down augmentation). Over/underfitting analysis: [`docs/RESULTS.md`](docs/RESULTS.md) and `reports/fit_report.md`.

Stage 1 scores are high partly because farm and non-farm images come from different source datasets. Stage 2 is one crop (sugar beet) in a controlled setup; expect lower accuracy on field photos.

## Limitations

A photo cannot measure soil moisture or rainfall. Disease, pests, nutrient deficiency, senescence and harvest stage can look like drought. The output is a visual stress estimate, not a confirmed drought measurement.
