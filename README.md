# Tomato Leaf Disease Classifier

A CNN-based image classifier that identifies tomato leaf diseases from photos, built with transfer learning (ResNet18) and served through a Streamlit web app.

## What it does

Given a close-up photo of a single tomato leaf, the model predicts one of 10 classes:

- Bacterial spot
- Early blight
- Late blight
- Leaf Mold
- Septoria leaf spot
- Spider mites (Two-spotted spider mite)
- Target Spot
- Tomato Yellow Leaf Curl Virus
- Tomato mosaic virus
- Healthy

## Screenshots

<img width="1912" height="880" alt="Screenshot 2026-08-01 195737" src="https://github.com/user-attachments/assets/71a8ad05-78e9-4595-b7cc-6f15ddd8f413" />
<img width="1848" height="733" alt="Screenshot 2026-08-01 195801" src="https://github.com/user-attachments/assets/32b33e2d-d9d8-4e02-a2d0-fda6f9f001d7" />
<img width="1502" height="485" alt="Screenshot 2026-08-01 195925" src="https://github.com/user-attachments/assets/8b539fe8-28d2-4031-9836-36dbb54aab14" />
<img width="1917" height="873" alt="Screenshot 2026-08-01 200709" src="https://github.com/user-attachments/assets/ed0d2caf-1ba8-4d52-9e39-94af02c12118" />


## How it works

- **Dataset:** [PlantVillage](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) (Kaggle), filtered to ~9,100 tomato leaf images across 10 classes
- **Model:** ResNet18 pretrained on ImageNet, fine-tuned via transfer learning (final layer replaced and retrained; earlier layers frozen)
- **Training:** 3 epochs, Adam optimizer, cross-entropy loss
- **Result:** ~88% accuracy on the validation set

## Project structure

```
├── plant_disease_classifier.ipynb   # Training notebook (run in Google Colab with GPU)
├── app.py                            # Streamlit web app for inference
├── requirements.txt                  # Python dependencies
└── README.md
```

## Running it yourself

1. **Train the model** (or retrain from scratch): open `plant_disease_classifier.ipynb` in Google Colab, run all cells top to bottom. This downloads the dataset, trains the model, and lets you save `plant_disease_model.pth`.
2. **Run the app locally:**
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```
   Make sure `plant_disease_model.pth` (from step 1) is in the same folder as `app.py`.

## Known limitations

- Trained only on **tomato** leaves — not other crops.
- Works reliably only on **close-up, isolated leaf photos** similar to the training data. Whole-plant or field photos are out-of-distribution and can produce confident but incorrect predictions — the app flags predictions below 50% confidence, but this is not a guarantee of correctness.
- This is a learning/portfolio project, not a diagnostic-grade agricultural tool.

## Possible next steps

- Expand to all 38 PlantVillage classes across multiple crops
- Fine-tune deeper ResNet layers instead of only the final layer
- Add an out-of-distribution detector rather than relying solely on confidence thresholding
