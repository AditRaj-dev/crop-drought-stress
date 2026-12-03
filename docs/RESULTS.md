# Results: benchmarks and real-world demo

## 1. Model benchmarks

Produced by `python -m src.benchmark` (full table in `reports/benchmarks.md`).
Test scores come from held-out test sets the models never saw in training. Speed: one image, CPU, 2 threads (like the free cloud server), mean of 30 runs on a laptop.

| Stage | Model | Test macro F1 | Accuracy | Key rates | Params (M) | File (MB) | CPU ms/image |
|---|---|---|---|---|---|---|---|
| 1 | **EfficientNet-B0 (in app)** | 0.991 | 0.991 | false-accept 0.4%, false-reject 1.3% | 4.0 | 16 | 20 |
| 1 | MobileNetV3-Large | 0.997 | 0.997 | false-accept 0.4%, false-reject 0.2% | 4.2 | 17 | 14 |
| 1 | ResNet50 | 0.994 | 0.994 | false-accept 0.7%, false-reject 0.6% | 23.5 | 94 | 101 |
| 2 | **EfficientNet-B0 (in app)** | 1.000 | 1.000 | drought recall 1.000, precision 1.000 | 4.0 | 16 | 24 |
| 2 | MobileNetV3-Large | 0.974 | 0.975 | drought recall 0.938, precision 1.000 | 4.2 | 17 | 15 |
| 2 | ResNet50 | 0.974 | 0.975 | drought recall 0.938, precision 1.000 | 23.5 | 94 | 75 |

Test-set sizes: Stage 1 = 1,570 images; Stage 2 = 40 images (24 no stress, 16 drought). On Stage 2, one error moves F1 by about 3 points, so the gaps between models there are not reliable.

Whole pipeline on unseen test images: 40/40 non-farm photos rejected; 16/16 drought plants flagged as drought; 24/24 watered plants called no stress.

### Version 2: fixing over/underfitting

Measured with `python -m src.fit_report` (`reports/fit_report.md`, curves in `reports/figures/`).

| Model (in app) | Version | Train F1 | Val F1 | Test F1 | Train / val loss | Best / last epoch | Fit |
|---|---|---|---|---|---|---|---|
| Stage 1 EfficientNet-B0 | v1 | 1.000 | 0.988 | 0.989 | 0.008 / 0.051 (6×) | 6 / 11 | mild overfit: memorised training set |
| Stage 1 EfficientNet-B0 | **v2** | 1.000 | 0.984 | **0.991** | 0.209 / 0.231 (1.1×) | 11 / 14 | good fit |
| Stage 2 EfficientNet-B0 | v1 | 0.889 | 0.956 | 0.921 | 0.344 / 0.194 | 3 / 8 | underfit: stopped too early |
| Stage 2 EfficientNet-B0 | **v2** | 0.978 | 1.000 | **1.000** | 0.285 / 0.336 | 26 / 32 | good fit |

Changes from v1 to v2 (`kaggle/all/run.py`):
1. Label smoothing 0.1: stops the model pushing every prediction to 100%, so it memorises less. (It also raises the loss floor, which is why v2 losses look higher.)
2. Partial fine-tuning: only the top 50% (Stage 1) or 30% (Stage 2) of the network is retrained, so a small dataset cannot overwrite the pretrained features.
3. Stronger weight decay: 0.01 (Stage 1), 0.05 (Stage 2).
4. Top-down augmentation for Stage 2: the plants are photographed from above, so vertical flips and 90° turns are valid new views.
5. Early-stopping ties go to the lower validation loss. With only 32 validation images, F1 often ties, and v1 stopped Stage 2 at epoch 3.

**Takeaway:** MobileNetV3-Large is the fastest (14 ms) and scored well on Stage 1. ResNet50 is about 6× larger and 4–7× slower, with no reliable accuracy gain. EfficientNet-B0 is in the app as the planned baseline; swapping to MobileNetV3 needs only the `STAGE1_CKPT` / `STAGE2_CKPT` settings.

## 2. Real-world photos (not from any training data)

Six photos from Wikimedia Commons, run through the full pipeline:

| Photo | What it shows | App result | Farm score | Correct? |
|---|---|---|---|---|
| Green rice paddy, Laos | young healthy rice in water | **No visible drought stress** (100%) | 1.00 | yes |
| Drought in East Africa | dry, barren landscape | **Uncertain**: asks for a clearer field photo | 0.59 | acceptable |
| Drought in Kenya | drought scene, no crop rows | **Rejected** | 0.05 | debatable |
| Tractor in rice field, Laos | farmers, tractor, raft | **Rejected** | 0.00 | wrong: people/vehicle dominate |
| City street, London | street and buildings | **Rejected** | 0.01 | yes |
| Golden retriever puppy | dog | **Rejected** | 0.01 | yes |

What this shows:
- The filter blocks clearly irrelevant photos (street, dog), so they never get a drought label.
- It is strict: farm photos dominated by people or machines are rejected. That is the safe failure (no wrong drought label), but it annoys users.
- The drought model learned from one crop (sugar beet) in indoor boxes. Real drought fields look different, so the app answers "uncertain" or rejects them instead of guessing. More field photos with drought labels would fix this; that is the main future work.

## 3. Screenshots

Healthy field (outside photo):

![Healthy rice field: no visible drought stress](screenshots/1_healthy_rice_field.png)

Dry landscape (outside photo): uncertain

![Drought landscape: uncertain](screenshots/2_uncertain_drought_landscape.png)

Non-farm photo: rejected

![Dog: rejected](screenshots/3_rejected_dog.png)

A drought-stressed test plant (from the held-out test split, not shown here for licence reasons) was flagged as **Visible drought stress, 74% confidence**. The screenshot is kept locally at `docs/screenshots/4_drought_test_plant.png`.

## Photo credits (Wikimedia Commons)

- *Green rice sheaves planted in a paddy field ... Don Det Laos*, CC BY-SA 4.0.
- *Drought in East Africa (6246)*, public domain.
- *Drought in Kenya (4690)*, public domain.
- *Two farmers driving a tractor ... Vang Vieng Laos*, CC BY-SA 4.0.
- *Barrett Street - the traffic-free part - Marylebone*, geograph.org.uk, CC BY-SA 2.0.
- *Callie the golden retriever puppy*, CC BY 3.0.
