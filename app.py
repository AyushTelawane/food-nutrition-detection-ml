"""
Food Nutrition Detection Web Application
-----------------------------------------
Upload a food photo, detect the food items using a Roboflow model,
and show estimated nutrition information for what was detected.
"""

import os
import json

import streamlit as st
from PIL import Image, ImageDraw
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient

# ---------------------------------------------------------
# Basic setup
# ---------------------------------------------------------

load_dotenv()  # reads the .env file and loads ROBOFLOW_API_KEY into the environment

# Two high-accuracy models are used together:
MODEL_IDS = [
    "ingredients-detector-tqvxr/3",  # mAP@50 89.0%, precision 90.9% — 271 classes:
                                      # everyday fruits, vegetables, pizza, chicken, cabbage, etc.
    "indianfoodnet-7mpua/2",         # mAP@50 92.8%, precision 91.4% — 30 Indian dish classes
                                      # (biryani, dosa, samosa, chole, palak paneer, etc.)
]
NUTRITION_FILE = "nutrition_data.json"
CONFIDENCE_THRESHOLD = 0.45  # both models have high precision, so a higher threshold stays reliable
MAX_ITEMS_SHOWN = 8  # keep the results readable even with two models running

st.set_page_config(page_title="Food Nutrition Detector", page_icon="🍽️", layout="centered")


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

@st.cache_data
def load_nutrition_data():
    """Load the local nutrition database. Returns an empty dict if the file is missing/broken."""
    try:
        with open(NUTRITION_FILE, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        st.error(f"Could not read {NUTRITION_FILE}. Nutrition lookups will not work.")
        return {}


def get_nutrition(food_name, nutrition_data):
    """Look up a food name in the nutrition database (case-insensitive)."""
    return nutrition_data.get(food_name.lower().strip())


def get_roboflow_client():
    """Create the Roboflow inference client, or return None if the API key is missing."""
    api_key = os.getenv("ROBOFLOW_API_KEY")
    if not api_key:
        return None
    return InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=api_key)


def draw_detections(image, predictions):
    """Draw bounding boxes and labels on a copy of the uploaded image."""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    for pred in predictions:
        # Roboflow returns center x/y plus width/height, so convert to corner coordinates.
        x_center, y_center = pred["x"], pred["y"]
        width, height = pred["width"], pred["height"]
        left = x_center - width / 2
        top = y_center - height / 2
        right = x_center + width / 2
        bottom = y_center + height / 2

        label = f'{pred["class"]} ({pred["confidence"] * 100:.0f}%)'
        draw.rectangle([left, top, right, bottom], outline="red", width=3)
        draw.text((left, max(top - 12, 0)), label, fill="red")

    return annotated


def clean_up_predictions(predictions, max_items):
    """
    Both models can return overlapping/duplicate boxes, and both may detect
    the same food (e.g. one model says "Pizza", the other also finds pizza).
    We keep only the single highest-confidence detection per food name
    (case-insensitive, so results from different models merge correctly),
    then keep the top few of those by confidence.
    """
    best_per_class = {}
    for pred in predictions:
        key = pred["class"].lower().strip()
        if key not in best_per_class or pred["confidence"] > best_per_class[key]["confidence"]:
            best_per_class[key] = pred

    cleaned = sorted(best_per_class.values(), key=lambda p: p["confidence"], reverse=True)
    return cleaned[:max_items]


def run_detection(client, image):
    """
    Send the image to each configured model and combine their predictions.
    Returns None only if every model fails; if at least one succeeds, we
    proceed with whatever results we got.
    """
    all_predictions = []
    successful_calls = 0

    for model_id in MODEL_IDS:
        try:
            result = client.infer(image, model_id=model_id)
            all_predictions.extend(result.get("predictions", []))
            successful_calls += 1
        except Exception as e:
            st.warning(f"One of the detection models could not be reached ({model_id}): {e}")

    if successful_calls == 0:
        st.error("Could not reach any food detection model. Check your internet connection and API key.")
        return None

    return all_predictions


# ---------------------------------------------------------
# Page content
# ---------------------------------------------------------

st.title("🍽️ Food Nutrition Detector")
st.write(
    "Upload a photo of a food item (or a few items). The app will detect what's "
    "in the picture and show **estimated** nutrition information for each item. "
    "Detected foods and portion sizes are estimates, not exact measurements."
)

nutrition_data = load_nutrition_data()

uploaded_file = st.file_uploader("Upload a food image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception:
        st.error("That file could not be read as an image. Please upload a valid JPG or PNG.")
        st.stop()

    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Analyze"):
        client = get_roboflow_client()

        if client is None:
            st.error(
                "No Roboflow API key found. Make sure ROBOFLOW_API_KEY is set in your .env file."
            )
            st.stop()

        with st.spinner("Detecting food items..."):
            predictions = run_detection(client, image)

        if predictions is None:
            # run_detection already showed an error message
            st.stop()

        # Keep only reasonably confident detections
        predictions = [p for p in predictions if p.get("confidence", 0) >= CONFIDENCE_THRESHOLD]

        if not predictions:
            st.info("No food items were confidently detected in this image.")
            st.stop()

        # This model often returns many overlapping/duplicate boxes for the same
        # dish, so we collapse those down to the best few unique guesses.
        predictions = clean_up_predictions(predictions, MAX_ITEMS_SHOWN)
        st.caption(
            "Detection and nutrition values shown here are estimates, not exact measurements."
        )

        st.subheader("Detected Food Items")
        annotated_image = draw_detections(image, predictions)
        st.image(annotated_image, caption="Detected items", use_container_width=True)

        total_calories = 0
        total_protein = 0
        total_carbs = 0
        total_fat = 0
        matched_count = 0

        for pred in predictions:
            food_name = pred["class"]
            confidence = pred["confidence"] * 100

            st.markdown(f"**{food_name.title()}** — {confidence:.1f}% confidence")

            info = get_nutrition(food_name, nutrition_data)
            if info is None:
                st.warning("Nutrition data unavailable for this item.")
                continue

            st.write(
                f"- Calories: {info['calories']} kcal ({info['serving_basis']})\n"
                f"- Protein: {info['protein_g']} g\n"
                f"- Carbohydrates: {info['carbs_g']} g\n"
                f"- Fat: {info['fat_g']} g"
            )

            total_calories += info["calories"]
            total_protein += info["protein_g"]
            total_carbs += info["carbs_g"]
            total_fat += info["fat_g"]
            matched_count += 1

        if matched_count > 1:
            st.subheader("Estimated Combined Totals")
            st.caption(
                "Assumes roughly one standard serving per detected item — "
                "a rough estimate, not an exact measurement."
            )
            st.write(
                f"- Total Calories: {total_calories:.0f} kcal\n"
                f"- Total Protein: {total_protein:.1f} g\n"
                f"- Total Carbohydrates: {total_carbs:.1f} g\n"
                f"- Total Fat: {total_fat:.1f} g"
            )
else:
    st.info("Upload an image above to get started.")
