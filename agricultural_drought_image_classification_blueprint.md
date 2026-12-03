# Image-Based Agricultural Drought-Stress Classification
## Revised Computer Vision Project Blueprint

**Project type:** Computer Vision / Deep Learning  
**Input:** RGB photographs only; no weather-station or environmental sensor inputs  
**System:** Two-stage image classification pipeline  
**Stage 1:** Agricultural vs non-agricultural image filtering  
**Stage 2:** Visual agricultural drought-stress classification  
**Suggested stack:** Python, PyTorch, torchvision/timm, scikit-learn, Streamlit

---

## 1. Project overview

The system accepts an image, checks whether it depicts an agricultural environment, and only then attempts to classify visible crop/field drought stress.

```text
Uploaded RGB image
       |
Image validation / quality checks
       |
Stage 1: Agricultural scene classifier
       |---- Non-agricultural / uncertain --> Reject or request another image
       |
Agricultural image
       |
Stage 2: Visual drought-stress classifier
       |---- No visible stress
       |---- Mild visible stress
       |---- Moderate visible stress
       |---- Severe visible stress
       |
Prediction + confidence + limitation notice
```

This is an **image-only visual assessment system**. It does not use rainfall, temperature, soil-moisture sensors, weather APIs, or satellite-derived climate indices as model inputs.

**Scientific naming:** Unless training images have independently verified drought labels, call the task *visual agricultural drought-stress classification*. A photograph alone cannot reliably prove that drought caused a plant's appearance. Disease, pests, nutrient deficiencies, herbicide damage, natural senescence, harvest stage, and poor irrigation can look similar. The system does not measure meteorological drought or actual soil moisture.

## 2. Objectives

1. Reject non-agricultural photographs before drought classification.
2. Recognise agricultural scenes across crops, backgrounds, lighting, and camera devices.
3. Classify visible stress into four categories.
4. Compare transfer-learning architectures fairly.
5. Support uncertain/out-of-distribution inputs rather than forcing a prediction.
6. Evaluate on images from unseen farms, plots, or collection sessions.

## 3. Stage 1 — Agricultural image filtering

### 3.1 Labels

Deployed output:
- `agricultural`
- `non_agricultural`
- `uncertain`

Maintain more detailed negative categories during dataset curation:
- Built environment: houses, roads, factories, indoor scenes.
- Non-agricultural natural scenes: mountains, deserts, forests, wild landscapes.
- Water/sky: lakes, rivers, sea, sky-only scenes.
- Irrelevant/unusable: screenshots, graphics, blurry or unrelated images.

### 3.2 Candidate architectures

| Model | Role | Reason |
|---|---|---|
| EfficientNet-B0 | Recommended first model | Strong transfer-learning baseline |
| MobileNetV3-Large | Lightweight alternative | Fast inference and smaller deployment |
| ResNet50 | Benchmark | Established CNN baseline |
| ConvNeXt-Tiny | Optional | Modern convolutional architecture |

Start with ImageNet-pretrained EfficientNet-B0. Compare MobileNetV3-Large and ResNet50.

### 3.3 Data

**Positive agricultural images:**
- [AgriField-40K](https://huggingface.co/datasets/dtu-pcas/AgriField-40K), a field-centric RGB dataset with 39,963 images.
- Additional real-field RGB datasets discovered through the [Agricultural Computer Vision Dataset Survey](https://smartfarminglab.github.io/field_dataset_survey/).
- Properly licensed and curated photographs representative of intended uploads.

**Negative images:**
- Non-agricultural natural scenes.
- Built environments, roads, houses, factories, interiors.
- Water bodies and unrelated outdoor scenes.
- Relevant classes from [Places365](http://places2.csail.mit.edu/) or appropriately licensed Open Images subsets.

**Domain-matching warning:** If users upload phone photographs, train and test the filter on ordinary ground-level photographs. Do not rely only on satellite images as negatives: the model may learn the difference between satellite and phone-camera styles instead of learning agriculture. [EuroSAT RGB](https://huggingface.co/datasets/giswqs/EuroSAT_RGB) is useful for land-use imagery, but it is an auxiliary experiment, not a substitute for ground-level negatives.

### 3.4 Gate policy

- High agricultural probability: pass to Stage 2.
- High non-agricultural probability: reject.
- Ambiguous probability: request a clearer/relevant image.

Tune thresholds on validation data. Pay special attention to the false-accept rate for non-agricultural images.

## 4. Stage 2 — Visual drought-stress classification

### 4.1 Proposed classes

| Class | Name | Visual interpretation |
|---|---|---|
| 0 | No visible drought stress | Healthy-looking crop/vegetation with no obvious drought symptoms |
| 1 | Mild visible stress | Limited drooping, slight loss of vigour, or mild drying |
| 2 | Moderate visible stress | More widespread wilting, leaf rolling, yellowing/drying, reduced canopy vigour |
| 3 | Severe visible stress | Extensive desiccation, dead/dry crop portions, major visible vegetation loss |

These are visual symptom categories, not universal agronomic drought thresholds. Crop type and growth stage matter. Define annotation rules with an agronomic expert or documented protocol.

### 4.2 Candidate architectures

| Model | Purpose | Recommendation |
|---|---|---|
| EfficientNet-B0 | Transfer-learning baseline | Train first |
| ResNet50 | CNN benchmark | Required comparison |
| MobileNetV3-Large | Lightweight benchmark | Required comparison |
| EfficientNet-B3 | Higher-capacity candidate | Try if dataset size supports it |
| ConvNeXt-Tiny | Modern CNN benchmark | Optional |
| ViT-B/16 | Transformer comparison | Optional; needs careful fine-tuning and sufficient data |

Recommended comparison: EfficientNet-B0, ResNet50, MobileNetV3-Large. Add EfficientNet-B3 or ViT only after the basic pipeline works. Dataset quality matters more than architecture size.

### 4.3 Transfer learning

1. Load ImageNet-pretrained weights.
2. Replace the original classification head with a four-class head.
3. Freeze the feature extractor and train the new head.
4. Unfreeze the last blocks and fine-tune with a lower learning rate.
5. Use early stopping based on validation macro F1.
6. Save the best checkpoint and preprocessing configuration.

## 5. Dataset plan

There may not be one public dataset with enough diverse, field-captured RGB photographs and reliable four-level drought labels. Use separate data collections for the agricultural gate and drought classifier.

| Dataset | What it provides | Intended use | Limitation |
|---|---|---|---|
| [AgriField-40K](https://huggingface.co/datasets/dtu-pcas/AgriField-40K) | 39,963 field-centric RGB images | Stage 1 positives / representation learning | Not drought-severity labelled |
| [Agricultural Computer Vision Dataset Survey](https://smartfarminglab.github.io/field_dataset_survey/) | Catalogue of field-scene datasets | Find additional crop/field images | Each dataset has its own licence and labels |
| [EuroSAT RGB](https://huggingface.co/datasets/giswqs/EuroSAT_RGB) | 27,000 satellite land-use images, 10 classes | Auxiliary land-use experiment | Satellite domain; not phone photos or drought labels |
| [Agricultural Climate Adaptation Research Dataset](https://huggingface.co/datasets/Mobiusi/Agricultural-Climate-Adaptation-Research-Dataset) | Advertised drought/recovery imagery and severity-related annotations | Candidate Stage 2 source after audit | Verify source, class definitions, licence, duplicates, and field realism |
| [PlantStress](https://ngdc.cncb.ac.cn/opia/dataset/datasets?dataId=31) | Sugar-beet stress images including drought and other stresses; RGB and other modalities | Supplementary controlled-stress experiment | Controlled phenotyping setting, crop-specific, multiple stress causes |
| [Places365](http://places2.csail.mit.edu/) | General scene-recognition images | Candidate non-agricultural negatives | Select relevant classes and verify licence |

### 5.1 Dataset audit

For each source:
- Verify download access and licence.
- Inspect real image samples and labels.
- Count images per class.
- Check resolution, corruption, duplicates, and near-duplicates.
- Record RGB vs non-RGB modalities.
- Record source, crop, capture setting, and label definition.
- Determine whether the label means drought specifically or generic plant stress.

Do not treat a dataset title or marketing description as proof of label quality.

### 5.2 If drought-labelled images are insufficient

Create a carefully annotated dataset:
1. Collect permitted public images or photographs from consenting contributors.
2. Obtain labels from field records, documented experimental drought treatments, or qualified agronomic annotation.
3. Use a written four-class annotation guide.
4. Have ambiguous cases reviewed by a second annotator.
5. Keep an `uncertain` / `not_assessable` category; do not force every image into a drought class.

A smaller trustworthy dataset is better than thousands of incorrectly labelled images.

**Do not label an image severe drought merely because it looks brown or dry.** It could be naturally senescent, harvested, diseased, burned, or seasonally dormant. If there is no reliable ground truth, label visible appearance rather than confirmed drought.

## 6. Image preprocessing

- Validate file type, dimensions, and integrity.
- Convert to RGB.
- Resize/crop to model input size.
- Convert to tensor and normalise using the pretrained model's expected statistics.

Suggested input sizes:
- EfficientNet-B0: 224 × 224.
- ResNet50: 224 × 224.
- MobileNetV3-Large: 224 × 224.
- EfficientNet-B3: typically 300 × 300.
- ViT-B/16: typically 224 × 224.

Training augmentation:
- Horizontal flip where orientation is not semantically important.
- Small rotations and moderate random crop/scale.
- Mild brightness/contrast variation.
- Mild colour variation.
- Optional blur/compression augmentation to simulate phone uploads.

Avoid aggressive colour transformations that erase yellowing, browning, and other drought-related visual cues. Validation/test preprocessing must be deterministic.

## 7. Splitting and leakage prevention

A random image-level split can place near-identical photographs of the same plot in both training and test sets, inflating results.

Suggested proportions: 70% train, 15% validation, 15% test. Prefer group-aware splitting by farm, field, plot, photographer, collection session, or source dataset. Keep near-duplicates and related images in the same split. Keep the test set untouched until final evaluation.

## 8. Training strategy

### Stage 1
- Binary cross-entropy / cross-entropy loss.
- AdamW optimiser and learning-rate scheduler.
- Early stopping on validation performance.
- Class weights if imbalanced.
- Tune agriculture acceptance threshold on validation data.

### Stage 2
- Four-class cross-entropy loss.
- AdamW optimiser.
- Class weights or carefully applied training-only oversampling.
- Fine-tune pretrained weights.
- Early stopping using validation macro F1.
- Save class mapping and preprocessing configuration.

Initial settings to experiment with (not guaranteed optimal):
- Batch size: 16 or 32, depending on GPU memory.
- Head learning rate: 1e-3.
- Fine-tuning learning rate: 1e-4 or lower.
- Weight decay: 1e-4.
- Up to 30–50 epochs with early stopping.

Record random seeds, package versions, splits, and experiment settings.

## 9. Evaluation

### Stage 1
- Accuracy, precision, recall, F1.
- Confusion matrix.
- Agricultural recall.
- False acceptance rate: non-agricultural images incorrectly passed to Stage 2.
- False rejection rate: agricultural images incorrectly rejected.

False acceptance is especially important because irrelevant images must not silently receive drought predictions.

### Stage 2
- Accuracy.
- Macro precision, recall, and F1.
- Per-class precision, recall, and F1.
- Confusion matrix.
- Balanced accuracy.
- Severe-stress recall.
- One-vs-rest ROC-AUC only when class support makes it meaningful.

Use macro F1 as the primary model-selection metric. Do not report accuracy alone.

## 10. Explainability and error analysis

Use Grad-CAM for CNNs such as ResNet and EfficientNet; Captum/Integrated Gradients are alternatives. These methods show influential image regions but do not prove scientifically valid reasoning.

Manually inspect:
- False severe-drought predictions.
- Disease mistaken for drought.
- Harvested/naturally dry fields mistaken for drought.
- Non-agricultural images accepted by Stage 1.
- Agricultural images rejected by Stage 1.
- Errors by crop, location, camera, and image source.

## 11. Confidence and rejection policy

A classifier should not always force an answer:
- Stage 1 rejects clearly non-agricultural images.
- Stage 1 returns uncertain near the decision boundary.
- Stage 2 returns a class only when confidence/calibration criteria are met.
- Low-confidence Stage 2 predictions return `uncertain / needs expert review`.

Choose thresholds using validation data. Softmax confidence is not a guarantee of correctness, especially for out-of-distribution images.

## 12. Inference pseudocode

```python
def predict_image(image):
    image = validate_and_preprocess_image(image)

    agriculture_probs = agriculture_model.predict(image)
    score = agriculture_probs["agricultural"]

    if score < AGRICULTURE_REJECT_THRESHOLD:
        return {"status": "rejected",
                "reason": "Image does not appear to show an agricultural scene."}

    if score < AGRICULTURE_ACCEPT_THRESHOLD:
        return {"status": "uncertain",
                "reason": "Please upload a clearer agricultural field image."}

    drought_probs = drought_model.predict(image)
    predicted_class = max(drought_probs, key=drought_probs.get)
    confidence = drought_probs[predicted_class]

    if confidence < DROUGHT_CONFIDENCE_THRESHOLD:
        return {"status": "uncertain",
                "reason": "Visible crop condition is ambiguous.",
                "probabilities": drought_probs}

    return {
        "status": "success",
        "class": predicted_class,
        "confidence": confidence,
        "probabilities": drought_probs,
        "notice": "Visual stress estimate, not a confirmed drought measurement."
    }
```

Thresholds are placeholders and must be selected from validation/calibration experiments.

## 13. Technology stack

| Task | Technology |
|---|---|
| Language | Python |
| Deep learning | PyTorch |
| Pretrained architectures | torchvision / timm |
| Image processing | Pillow, OpenCV |
| Dataset handling | pandas, NumPy |
| Evaluation | scikit-learn |
| Augmentation | torchvision transforms / Albumentations |
| Explainability | Captum, pytorch-grad-cam |
| Visualisation | Matplotlib |
| Model storage | PyTorch state dictionaries |
| Optional app | Streamlit |
| Experiment tracking | CSV/JSON logs or MLflow |

## 14. Project structure

```text
agricultural-drought-vision/
├── data/
│   ├── raw/
│   │   ├── agriculture/
│   │   ├── non_agriculture/
│   │   └── drought_stress/
│   ├── processed/
│   └── splits/
├── notebooks/
│   ├── 01_dataset_audit.ipynb
│   ├── 02_filter_eda.ipynb
│   ├── 03_drought_dataset_eda.ipynb
│   ├── 04_train_agriculture_classifier.ipynb
│   ├── 05_train_drought_classifier.ipynb
│   ├── 06_model_comparison.ipynb
│   └── 07_gradcam_error_analysis.ipynb
├── src/
│   ├── dataset.py
│   ├── transforms.py
│   ├── models.py
│   ├── train_filter.py
│   ├── train_drought.py
│   ├── evaluate.py
│   ├── inference.py
│   └── explainability.py
├── checkpoints/
│   ├── agriculture_filter_best.pth
│   └── drought_classifier_best.pth
├── reports/
│   ├── figures/
│   ├── metrics/
│   └── final_report.md
├── app/
│   └── streamlit_app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 15. Implementation phases

### Phase 1 — Dataset audit
- Download candidate datasets.
- Verify licences, citations, labels, and image samples.
- Count images per class and identify duplicates.
- Decide whether drought labels are trustworthy.
**Deliverable:** Dataset audit report.

### Phase 2 — Agricultural filter
- Build positive and negative image collections.
- Create group-aware splits.
- Fine-tune EfficientNet-B0.
- Compare MobileNetV3-Large and ResNet50.
- Tune rejection threshold.
**Deliverable:** Trained agricultural image gate.

### Phase 3 — Drought-stress dataset
- Finalise annotation guide.
- Map trustworthy source labels to four categories.
- Exclude ambiguous images from supervised target.
- Split by farm/field/source.
**Deliverable:** Audited drought-stress dataset.

### Phase 4 — Drought classifier
- Fine-tune EfficientNet-B0.
- Compare ResNet50 and MobileNetV3-Large.
- Optionally test EfficientNet-B3 or ViT.
- Address imbalance and select by validation macro F1.
**Deliverable:** Trained drought-stress classifier.

### Phase 5 — Evaluation
- Evaluate both stages on held-out test data.
- Report class-wise metrics and confusion matrices.
- Generate Grad-CAM.
- Inspect errors and domain shifts.
**Deliverable:** Evaluation report.

### Phase 6 — Integration
- Connect both models.
- Add image validation and uncertain/rejection states.
- Build optional Streamlit upload interface.
- Display class, confidence, and limitation notice.
**Deliverable:** Working demo.

## 16. Expected outputs

1. Dataset audit and licence report.
2. Agricultural vs non-agricultural classifier.
3. Four-class visual drought-stress classifier.
4. Model comparison across CNN architectures.
5. Stage 1 and Stage 2 confusion matrices.
6. Macro F1 and class-wise metrics.
7. Grad-CAM visualisations.
8. Saved model checkpoints.
9. Integrated inference script.
10. Optional Streamlit application.

Never fabricate accuracy values. Populate result tables only after running experiments on the held-out test set.

## 17. Key limitations

- RGB images do not directly measure soil moisture or rainfall deficit.
- Visual symptoms are not unique to drought.
- Crop species and growth stage affect appearance.
- Cameras, countries, lighting, and sources create domain shift.
- Public drought image datasets may be small or weakly labelled.
- A model may learn background, soil colour, camera style, or dataset-source shortcuts.
- A model trained on one crop may not generalise to another.
- A confident prediction is not necessarily correct.

Call the output a visual drought-stress estimate unless independent drought ground truth supports a stronger claim.

## 18. Final recommended experiment

**Stage 1**
- Data: AgriField-40K plus curated non-agricultural ground-level images.
- Model: EfficientNet-B0.
- Benchmarks: MobileNetV3-Large and ResNet50.
- Output: Agricultural / Non-agricultural / Uncertain.

**Stage 2**
- Data: Audited drought-stress image dataset plus carefully annotated field images if needed.
- Model: EfficientNet-B0.
- Benchmarks: ResNet50 and MobileNetV3-Large.
- Output: No visible stress / Mild / Moderate / Severe visible stress / Uncertain.

**Evaluation**
- Group-aware train/validation/test splits.
- Macro F1 and class-wise recall.
- False acceptance rate for Stage 1.
- Severe-stress recall for Stage 2.
- Grad-CAM and manual error analysis.

## 19. References

1. AgriField-40K: https://huggingface.co/datasets/dtu-pcas/AgriField-40K
2. Agricultural Computer Vision Dataset Survey: https://smartfarminglab.github.io/field_dataset_survey/
3. EuroSAT RGB: https://huggingface.co/datasets/giswqs/EuroSAT_RGB
4. Agricultural Climate Adaptation Research Dataset: https://huggingface.co/datasets/Mobiusi/Agricultural-Climate-Adaptation-Research-Dataset
5. PlantStress: https://ngdc.cncb.ac.cn/opia/dataset/datasets?dataId=31
6. Places365: http://places2.csail.mit.edu/
7. PyTorch: https://pytorch.org/
8. torchvision models: https://pytorch.org/vision/stable/models.html
9. timm: https://huggingface.co/docs/timm/
10. scikit-learn metrics: https://scikit-learn.org/stable/modules/model_evaluation.html
11. Captum: https://captum.ai/
12. Grad-CAM implementation: https://github.com/jacobgil/pytorch-grad-cam

## 20. Decisions to finalise before implementation

1. Are user images ordinary phone photographs, drone photographs, or satellite images? Datasets and model must match the intended image domain.
2. Should it accept any agricultural field or focus on particular crops?
3. Can drought labels be independently verified, or is the task visual drought-like stress classification?
4. Is the deliverable a notebook/model only, or should it include a web application?

These choices determine whether the final model is scientifically defensible.
