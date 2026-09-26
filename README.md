# Food Nutrition Detector

A Streamlit web app that detects food items in an uploaded photo and shows estimated
nutrition information for each detected item.

## How it works

1. User uploads a food photo (JPG/JPEG/PNG).
2. The image is sent to **two** pretrained Roboflow object-detection models,
   both with high published, verified accuracy:
   - `ingredients-detector-tqvxr/3` (mAP@50 89.0%, precision 90.9%) — 271 classes
     covering everyday fruits, vegetables, and foods (apple, pizza, chicken,
     cabbage, cheese, rice, etc.)
   - `indianfoodnet-7mpua/2` (mAP@50 92.8%, precision 91.4%) — 30 Indian dish
     classes (biryani, dosa, samosa, chole, palak paneer, gulab jamun, etc.)
3. Results from both models are combined. If both detect the same food, the
   higher-confidence detection is kept.
4. Each detected food name is looked up in `nutrition_data.json`.
5. Calories, protein, carbohydrates, and fat are displayed per item, plus a combined
   total when more than one food is detected.

All nutrition values are **estimates** based on typical serving sizes — the app does
not measure exact portions from the photo.

**Coverage note:** `ingredients-detector-tqvxr/3` has 271 total classes, but only
~100 are documented on its public page; the rest may appear as "Nutrition data
unavailable" until added to `nutrition_data.json` using the detected class name.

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

- The detection model is a free, publicly available model and will occasionally
  misidentify food items, especially foods outside its training data.
- Nutrition values assume a standard serving/100 g and are not personalized or
  exact.
