# 🌿 Plant Disease Detector

A farmer (or student) uploads a photo of a leaf and gets the **likely disease, a confidence score and a basic treatment tip**.
Built with **transfer learning (MobileNetV2)** in TensorFlow/Keras and a **Streamlit** web app.

> Phase 0 · Deep Learning · Mandatory project · 23 Dec 2026 – 12 Jan 2027

## What it does
- Classifies a leaf photo into crop + disease classes (38 classes with the PlantVillage dataset).
- Shows the top-3 predictions with confidence bars.
- Gives general advice for the predicted disease and warns when the model is unsure.
- Training script, evaluation script (classification report + confusion matrix) and the web app are separate, so each step is reproducible.

## Project structure
```
plant-disease-detector/
├── app.py            # Streamlit web app
├── train.py          # transfer learning: train head, then fine-tune top layers
├── evaluate.py       # metrics, classification report, confusion matrix, top mistakes
├── utils.py          # preprocessing, prediction, class names, treatment tips
├── requirements.txt
├── models/           # created by train.py (model, class names, curves, metrics)
└── data/             # you add the dataset here (not committed)
```

## 1. Get the dataset
Use the **PlantVillage** dataset (about 54k leaf images, 38 classes). Any one of these works:
- Kaggle: search "PlantVillage" or "New Plant Diseases Dataset" (download the `train` folder)
- GitHub: `spMohanty/PlantVillage-Dataset` (use the `raw/color` folder)
- TensorFlow Datasets: `plant_village`

Arrange it as one folder per class:
```
data/
  Tomato___Early_blight/   img1.jpg ...
  Tomato___healthy/        ...
  Potato___Late_blight/    ...
```
Class folders are named `Crop___Disease`; the app turns these into readable names.

## 2. Set up
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Train
```bash
python train.py --data_dir data --epochs 8 --fine_tune_epochs 5
```
- **Phase 1:** the MobileNetV2 base is frozen and only the new classification head is trained.
- **Phase 2:** the top 30 layers are unfrozen and trained with a very small learning rate.
- Augmentation (flip, rotation, zoom, contrast) is built into the model and only runs during training.
- A GPU (for example a free Colab or Kaggle GPU) makes this much faster. On a CPU, try `--epochs 3 --fine_tune_epochs 2` first.

Outputs go to `models/`: `plant_model.keras`, `class_names.json`, `training_curves.png`.

## 4. Evaluate
```bash
python evaluate.py --data_dir data
```
Writes `metrics.json`, `classification_report.txt` and `confusion_matrix.png` to `models/`, and prints the most common mistakes. It uses the same validation split as training (same seed).

## 5. Run the app
```bash
streamlit run app.py
```

## 6. Deploy (public URL)
1. Push this folder to a GitHub repo (the trained model is roughly 10–20 MB, so it can be committed; use Git LFS if you add larger models).
2. Go to share.streamlit.io, connect the repo and choose `app.py`.
3. Add the live link and a screenshot to this README.

## Results (fill in after training)
| Metric | Value |
|---|---|
| Validation accuracy | _TBD_ |
| Number of classes | _TBD_ |
| Training time / hardware | _TBD_ |
| Hardest classes (from confusion matrix) | _TBD_ |

## Limitations (be upfront about these in interviews)
- PlantVillage photos are taken on plain backgrounds in controlled light, so accuracy on real field photos is usually **lower** than the validation score. Test with your own phone photos and report the difference.
- The model only knows the crops and diseases in its training data and will still guess on anything else.
- Treatment tips are general guidance, not a prescription. The app tells users to confirm with a local agriculture expert before spraying.

## Ideas to extend it
- Add Grad-CAM to show which part of the leaf the model looked at.
- Collect 50–100 of your own field photos and fine-tune on them.
- Add Hindi labels and tips for the advice text.
- Compare MobileNetV2 with EfficientNetB0 or ResNet50 and tabulate size, speed and accuracy.

## Checklist for the 21-day window
- [ ] Day 1–3: download data, check class folders, look at sample images
- [ ] Day 4–8: train the frozen baseline and record accuracy
- [ ] Day 9–13: fine-tune, evaluate, read the confusion matrix
- [ ] Day 14–17: build and polish the Streamlit app
- [ ] Day 18–19: test with your own photos, note the gap
- [ ] Day 20–21: deploy, finish this README, record a short demo

## Tech stack
Python · TensorFlow/Keras · MobileNetV2 (transfer learning) · scikit-learn · Matplotlib · Streamlit

## Resume bullet (edit with your real numbers)
- Built a plant disease detector (MobileNetV2 transfer learning, TensorFlow) classifying 38 crop-disease classes with **XX%** validation accuracy; deployed as a Streamlit app with confidence scores and treatment tips.
