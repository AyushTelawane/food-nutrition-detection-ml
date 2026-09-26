# Food Nutrition Detector

A Streamlit web app that detects food items in an uploaded photo and shows estimated
nutrition information for each detected item.

## How it works

1. User uploads a food photo (JPG/JPEG/PNG).
2. The image is sent to a single pretrained Roboflow object-detection model,
   `indianfoodnet-7mpua/2` (mAP@50 92.8%, precision 91.4%) — 30 Indian dish
   classes: AlooGobi, AlooMasala, Bhatura, BhindiMasala, Biryani, Chai, Chole,
   CoconutChutney, Dal, Dosa, DumAloo, FishCurry, Ghevar, GreenChutney,
   GulabJamun, Idli, Jalebi, Kebab, Kheer, Kulfi, Lassi, MuttonCurry,
   OnionPakoda, PalakPaneer, Poha, RajmaCurry, RasMalai, Samosa, ShahiPaneer,
   WhiteRice.
3. Each detected food name is looked up in `nutrition_data.json`.
4. Calories, protein, carbohydrates, and fat are displayed per item, plus a combined
   total when more than one food is detected.

All nutrition values are **estimates** based on typical serving sizes — the app does
not measure exact portions from the photo.

**Scope note:** this model only recognizes the 30 Indian dishes listed above.
Non-Indian foods (pizza, burger, fruits, etc.) will not be detected. Several
broader "everyday food" models were tried and gave unreliable, high-confidence
wrong results in practice despite reporting decent accuracy on their own
training data — a known risk with small, self-reported community datasets. This
model was kept because it's trained on a much larger, purpose-built dataset
(nearly 13,000 images for 30 classes) and performed reliably in testing.

## Project structure

```
project3/
├── app.py               # Main Streamlit application
├── nutrition_data.json  # Local nutrition database (food name -> nutrition info)
├── requirements.txt     # Python dependencies
├── .env                 # Roboflow API key (NOT committed to Git)
├── .gitignore
└── README.md
```

## Setup (for teammates cloning this repo)

1. Clone the repo and open a terminal in the `project3` folder.
2. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Create a `.env` file in the project root (this file is git-ignored and must be
   created locally by each person) with your own Roboflow API key:
   ```
   ROBOFLOW_API_KEY=your_key_here
   ```
   Get a free key from https://app.roboflow.com under Workspace Settings > API Keys.
5. Run the app:
   ```
   streamlit run app.py
   ```

## Adding more foods

To support a food that currently shows "Nutrition data unavailable," add an entry to
`nutrition_data.json` using the detected class name (lowercase) as the key:

```json
"food name": {"calories": 100, "protein_g": 5, "carbs_g": 10, "fat_g": 3, "serving_basis": "per 100 g"}
```

## Known limitations

- Only the 30 Indian dishes listed above are detected. Any other food in a
  photo will not be recognized.
- The detection model will occasionally misidentify food items, especially in
  cluttered photos or foods that look visually similar to its trained classes.
- Nutrition values assume a standard serving/100 g and are not personalized or
  exact.
