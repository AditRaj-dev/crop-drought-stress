# Viva Questions and Answers
## Image-Based Agricultural Drought-Stress Classification

Short model answers. Say them in your own words. If asked for results, quote only numbers from `reports/metrics/*.json`; never guess.

---

## A. Project overview

**1. What is your project in one sentence?**
A two-stage deep-learning system: it checks that an uploaded photo shows farmland, then classifies the crop as showing no visible stress or visible drought stress. The design allows four severity levels (none, mild, moderate, severe), but no public dataset had verified severity labels, so the trained version uses two classes.

**2. Why two stages instead of one model?**
A single drought model would give a drought label to any image, even a selfie or a road. Stage 1 rejects non-farm images, so only relevant images reach Stage 2. Each model also gets a simpler job.

**3. What is the input and output?**
Input: one RGB photo (phone or drone). Output: a status (success, rejected or uncertain), the stress class, a confidence score, the class probabilities and a limitation notice.

**4. Why do you call it "visual drought-stress" and not "drought detection"?**
A photo cannot prove the cause. Disease, pests, nutrient deficiency, herbicide damage, natural ageing (senescence) and harvest can look like drought. We classify what is visible, not soil moisture or rainfall.

**5. Do you use weather or sensor data?**
No. The system uses images only. That is a design choice and also a limitation.

**6. Who would use this?**
Farmers, extension workers or agronomists who want a quick screening from a phone or drone photo. It is a screening aid, not a replacement for expert diagnosis.

---

## B. Models and algorithms

**7. Which models did you use?**
EfficientNet-B0 is the main model for both stages. ResNet50 and MobileNetV3-Large are comparison models. EfficientNet-B3 is optional when there is more data.

**8. Why EfficientNet-B0?**
It gives high ImageNet accuracy for few parameters (about 5.3 M), because it scales network depth, width and input resolution together (compound scaling). It trains fast on a free Colab/Kaggle GPU.

**9. Why compare with ResNet50 and MobileNetV3?**
ResNet50 is a standard, well-known CNN baseline (about 25 M parameters) with residual (skip) connections. MobileNetV3-Large is a lightweight model for phones and fast inference. Comparing them shows the trade-off between accuracy and size.

**10. What is a CNN?**
A convolutional neural network. It learns filters that slide over the image. Early layers detect edges and colours. Deeper layers detect textures and objects. Pooling reduces size, and a final fully connected layer gives class scores.

**11. What is a residual connection (ResNet)?**
A shortcut that adds a layer's input to its output: `y = F(x) + x`. It lets gradients flow through very deep networks and solves the vanishing-gradient / degradation problem.

**12. What is special about MobileNetV3?**
It uses depthwise separable convolutions (far fewer multiplications), inverted residual blocks, squeeze-and-excitation attention and the hard-swish activation. It was designed with neural architecture search.

**13. What is EfficientNet's MBConv block?**
A mobile inverted bottleneck: expand channels with a 1×1 convolution, apply a depthwise convolution, apply squeeze-and-excitation, then project back with a 1×1 convolution. It is light but accurate.

**14. What is transfer learning and why use it?**
We start from weights trained on ImageNet (1.2 M images, 1,000 classes). Those weights already detect edges, textures and shapes. We only adapt them to our task, so we need far less data and training time.

**15. Explain your training procedure.**
1. Load ImageNet weights.
2. Replace the last layer with a new layer (2 outputs for each stage; 4 for Stage 2 if severity data becomes available).
3. Freeze the backbone and train only the new head for a few epochs (learning rate 1e-3).
4. Unfreeze the whole network and fine-tune with a lower learning rate (1e-4) and a cosine schedule.
5. Keep the checkpoint with the best validation macro F1. Stop early if it does not improve for 5 epochs.

**16. Why freeze first, then unfreeze?**
The new head starts random. Its large early gradients would damage the pretrained features. Training the head first and then fine-tuning gently protects those features.

**17. Which loss function and optimiser?**
Cross-entropy loss with class weights. The optimiser is AdamW (Adam with decoupled weight decay 1e-4).

**18. What is cross-entropy?**
`−log(p_true)`: the negative log of the probability the model gives the correct class. It is small when the model is confident and correct.

**19. Why AdamW instead of SGD?**
Adam adapts the learning rate for each parameter, so it converges fast and needs little tuning. AdamW applies weight decay correctly (separate from the gradient update), which regularises better.

**20. How do you handle class imbalance?**
Class weights in the loss: weight = total images / (number of classes × images in that class). Rare classes such as "severe" count more. We also use macro F1, which treats every class equally.

**21. What is softmax?**
It turns raw scores (logits) into probabilities that are positive and sum to 1: `p_i = e^{z_i} / Σ e^{z_j}`.

**22. What is temperature scaling?**
A calibration method. We divide the logits by a single number T, learned on the validation set, before softmax. It makes the confidence match how often the model is actually right. It does not change the predicted class.

**23. What is mixed precision (AMP)?**
Some computation runs in 16-bit floats instead of 32-bit. Training is faster and uses less GPU memory. A gradient scaler prevents small gradients from rounding to zero.

**24. Which hyperparameters did you use?**
Batch size 32, head learning rate 1e-3, fine-tuning learning rate 1e-4, weight decay 1e-4, up to 30 epochs, early-stopping patience 5, seed 42.

---

## C. Dataset

**25. Which datasets did you use?**
- Stage 1 (10,197 images): 5,198 farm images sampled from AgriField-40K (39,963 field RGB images, Hugging Face, CC-BY-SA-4.0); 4,999 non-farm images: 3,500 from Places365 (35 ground-level scene classes) and 1,499 from NWPU-RESISC45 (10 non-farm aerial classes).
- Stage 2 (240 images): PlantStress, sugar-beet plants photographed in a controlled setup. "Sufficient water" boxes = no stress (168); "drying" boxes = drought stress (72).
- Split by group (Stage 2: by plant box, 30 boxes), about 70/15/15.

**25a. Why only two classes in Stage 2?**
PlantStress records only the watering treatment (watered or drying), not severity. Splitting it into mild/moderate/severe would mean inventing labels. A second candidate dataset (Mobiusi, Hugging Face) was not accessible. Four levels is future work.

**25b. How did you stop the model learning the date instead of the stress?**
Drought symptoms take time to appear, so we used only the later dates (from 23 Feb 2018) for the drying boxes. We applied the same date cutoff to the watered boxes. Otherwise "no stress" would include young, small plants, and the model could learn plant size instead of stress.

**26. Why do you need aerial negatives?**
Users upload drone photos too. If all negatives were ground-level, the model could learn "seen from above = farm" instead of learning what farmland looks like.

**27. How did you split the data?**
70% train, 15% validation, 15% test. The split is by group (farm, plot, session or source), not by single image.

**28. Why split by group?**
Photos of the same plot look almost identical. If one is in training and its twin is in testing, the test score is inflated. This is data leakage.

**29. What is data leakage?**
Test information reaching training. The model looks better than it really is on new data.

**30. What did the dataset audit check?**
Access and licence, real samples, counts per class, image resolution, corrupt files, duplicates and near-duplicates, capture setting, and whether a label means drought or generic stress.

**31. What is source confounding?**
If most "severe" images come from one dataset, the model can learn that dataset's camera or background instead of the stress. We check a source × class table to detect this.

**32. Why not label every brown field as severe drought?**
Brown can mean harvest, senescence, dormancy, disease or fire. Wrong labels teach the model wrong things. A smaller correct dataset is better than a large wrong one.

---

## D. Preprocessing and augmentation

**33. What preprocessing do you do?**
Check the file is a readable image, fix phone rotation from EXIF data, convert to RGB, resize to 224×224 (300×300 for B3), convert to a tensor and normalise with ImageNet mean and standard deviation.

**34. Why normalise with ImageNet statistics?**
The pretrained weights expect inputs with that mean and spread. Other statistics would shift the features.

**35. Which augmentations did you use?**
Random resized crop, horizontal flip, small rotation (±10°), mild brightness and contrast changes. Validation and test use a fixed resize and centre crop only.

**36. Why only mild colour augmentation?**
Yellowing and browning are the drought symptoms. Strong colour changes would erase or fake them and confuse the labels.

**37. Why augment at all?**
It shows the model more variety (angle, light, framing), which reduces overfitting and improves generalisation.

---

## E. Evaluation

**38. Which metrics did you use?**
Accuracy, precision, recall, F1 per class, macro F1, confusion matrix. For Stage 1: false-acceptance and false-rejection rates. For Stage 2: drought-class recall. Quadratic weighted kappa is computed too; it matters most when there are several ordered levels.

**39. Why macro F1 and not accuracy?**
With imbalanced classes, a model can get high accuracy by always predicting the common class. Macro F1 averages F1 over classes equally, so rare classes count.

**40. Define precision, recall and F1.**
- Precision = TP / (TP + FP): of the predicted positives, how many are right.
- Recall = TP / (TP + FN): of the real positives, how many we found.
- F1 = 2PR / (P + R): the harmonic mean of the two.

**41. What is a confusion matrix?**
A table of true class against predicted class. The diagonal shows correct predictions. Off-diagonal cells show which classes get confused.

**42. What is the false-acceptance rate and why does it matter?**
The share of non-farm images that Stage 1 lets through. These images would get a meaningless drought label, so it must stay low.

**43. What is quadratic weighted kappa?**
An agreement score for ordered classes. Large mistakes (none → severe) are penalised more than small ones (mild → moderate). 1 means perfect agreement; 0 means chance level.

**44. Why is drought-class recall important?**
Missing a stressed crop costs the most, because the farmer does not act in time. The drought class is also the smaller class (72 of 240 images), so accuracy alone would hide misses.

**45. What were your results?** (from `reports/metrics/`, held-out test sets)
- Stage 1 (1,570 test images): EfficientNet-B0 macro F1 0.991. It let through 0.4% of non-farm photos and rejected 1.3% of farm photos. MobileNetV3 scored 0.997; ResNet50 0.994.
- Stage 2 (40 test images): EfficientNet-B0 macro F1 1.000 (no errors). MobileNetV3 and ResNet50 0.974 (1 error each).
- Whole pipeline on unseen test photos: 40 of 40 non-farm photos rejected; 16 of 16 drought plants flagged; 24 of 24 watered plants called no stress.
- These are version 2 models. Version 1 Stage 2 scored 0.921 because it underfit (see 45d).

**45d. Did your model overfit or underfit? How did you measure it?**
We scored each model on its own training set, the validation set and the test set, and plotted train and validation loss per epoch (`src/fit_report.py`).
- Version 1, Stage 1: train F1 1.000 vs test 0.989, and validation loss 6× the training loss: mild overfitting (memorising).
- Version 1, Stage 2: train F1 0.889, lower than validation 0.956: underfitting. Early stopping ended training at epoch 3 because scores on the small validation set tied.
- Fixes in version 2: label smoothing 0.1, retraining only the top layers, stronger weight decay, top-down flips and rotations for Stage 2, and breaking early-stopping ties by validation loss.
- Result: Stage 1 train/val loss ratio went from 6× to 1.1×; Stage 2 trained to epoch 26 and reached test F1 1.000.

**45e. Then is the model perfect?**
No. 1.000 on 40 test images of one crop in one lab setting is not proof of real-world accuracy. On real drought field photos the app says "uncertain" or rejects them. That is a data limitation, not a fitting problem: the fix is labelled field photos.

**45c. Why did you add PlantStress images to the Stage 1 farm class?**
At first the filter rejected the drought photos (indoor plant boxes), because no farm training image looked like that. The two stages must agree on what counts as agricultural. We added the PlantStress images to the farm class, keeping each image in the same train/val/test split as in Stage 2 so nothing leaked.
- Stage 2 (40 test images): EfficientNet-B0 macro F1 0.921 (3 errors; drought recall 0.875). MobileNetV3 0.974 (1 error). ResNet50 1.000 (no errors).

**45a. Why are the scores so high? Do you trust them?**
Partly, no. Stage 1 farm and non-farm images come from different datasets, which makes the task easier than real uploads. Stage 2 has only 40 test images of one crop in a controlled setup; one error changes F1 by about 3 points, so the differences between models are not reliable. On real field photos, accuracy would be lower.

**45b. Why deploy EfficientNet-B0 if ResNet50 scored higher on Stage 2?**
The gap is 3 test images, which is within noise. EfficientNet-B0 is about 6× smaller (16 MB vs 94 MB) and faster on the free CPU server. With more data, we would compare again.

**46. What are overfitting and underfitting? How do you detect them?**
Overfitting: training loss keeps falling while validation loss rises; the model memorises. Underfitting: both stay high; the model is too weak or trained too little. Early stopping, augmentation, weight decay and transfer learning fight overfitting.

---

## F. Confidence and explainability

**47. What happens when the model is unsure?**
Stage 1 rejects images with an agricultural probability below 0.30 and returns "uncertain" between 0.30 and 0.70. Stage 2 returns "uncertain / needs expert review" if its top probability is below 0.55. These are starting values to tune on validation data.

**48. Is a high softmax score always correct?**
No. Networks can be confidently wrong, especially on unfamiliar images. That is why we calibrate, use thresholds and show a limitation notice.

**49. What is Grad-CAM?**
Gradient-weighted Class Activation Mapping. It uses the gradients of the predicted class flowing into the last convolutional layer to make a heat map of the image regions that drove the prediction. It shows where the model looked, not proof that it reasoned correctly.

**50. How would you use Grad-CAM in this project?**
To check that the model looks at the crop and not at the sky, soil colour or a watermark. If it looks at the background, it has learned a shortcut.

---

## G. Implementation

**51. Which tools did you use?**
Python, PyTorch, torchvision (pretrained models), scikit-learn (metrics), Pillow (images), Streamlit (web app). Training ran on a Colab/Kaggle GPU.

**52. How does the web app work?**
Streamlit page: the user uploads a photo, the app shows it, runs both stages, and displays the result, the confidence, a probability bar chart and the limitation notice. Models are loaded once and cached.

**53. How are models saved?**
As a PyTorch file with the architecture name, class names, input size, calibration temperature and weights (`state_dict`). The app rebuilds the model from these.

**54. Why Streamlit?**
A working web interface in pure Python, with no separate frontend code. It suits a demo.

---

## H. Limitations and future work

**55. What are the limitations?**
- RGB cannot measure soil moisture or rainfall.
- Other problems look like drought.
- Crop type and growth stage change appearance.
- Different cameras, countries and light cause domain shift.
- Public drought-labelled images are few and weakly labelled. Stage 2 has only 240 images of one crop (sugar beet) in a controlled setup, so it may not work on field photos of other crops.
- Stage 1 has no drone-view non-farm images (only satellite), so drone uploads are less tested.
- The model may learn shortcuts (background, source).

**56. How would you improve it?**
- More field images labelled by agronomists, with checked annotator agreement.
- Add a fifth "other stress / disease" class.
- Tile large drone images instead of shrinking them.
- Combine with weather or satellite indices (NDVI).
- Ordinal loss (CORAL) for the ordered classes.
- Deploy a small model (MobileNet) on phones.

**57. What would you do differently?**
Collect labelled field data earlier. Data quality matters more than model size.

---

## Quick facts to remember

| Item | Value |
|---|---|
| Stages | 2 (filter, then drought) |
| Stage 2 classes | No stress, Drought stress (+ uncertain output); 4 levels = future work |
| Stage 1 data | 10,197 images (AgriField-40K, Places365, NWPU-RESISC45) |
| Stage 2 data | 240 images (PlantStress sugar beet, date-matched, split by box) |
| Main model | EfficientNet-B0, ImageNet-pretrained |
| Comparisons | ResNet50, MobileNetV3-Large |
| Input size | 224 × 224 |
| Loss / optimiser | Weighted cross-entropy / AdamW |
| Learning rates | 1e-3 head, 1e-4 fine-tune |
| Selection metric | Validation macro F1 |
| Split | 70 / 15 / 15, grouped |
| Calibration | Temperature scaling |
| Explainability | Grad-CAM |
| App | Streamlit |
