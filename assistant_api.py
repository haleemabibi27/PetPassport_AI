
import json
from pathlib import Path
from io import BytesIO

import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel

PROJECT = Path(__file__).parent

INFO_FILE = PROJECT / "breed_information" / "cat_breeds.json"
SOURCE_FILE = PROJECT / "breed_information" / "sources.json"

MODEL_FILE = PROJECT / "models" / "best_model.keras"
CLASS_FILE = PROJECT / "models" / "class_names.json"

IMAGE_SIZE = (224, 224)

# Load breed information
with open(INFO_FILE, encoding="utf-8") as file:
    breeds = json.load(file)

# Load sources
with open(SOURCE_FILE, encoding="utf-8") as file:
    source_data = json.load(file)

sources = {
    source["id"]: source
    for source in source_data["sources"]
}

# Load class names
with open(CLASS_FILE, encoding="utf-8") as file:
    class_data = json.load(file)

if isinstance(class_data, list):
    class_names = class_data
elif "class_names" in class_data:
    class_names = class_data["class_names"]
else:
    class_names = [
        name for name, index in
        sorted(class_data.items(), key=lambda item: int(item[1]))
    ]

# Load trained model
model = load_model(MODEL_FILE)

topics = {
    "origin": [
        "origin", "history", "where", "developed",
        "come from", "originally from", "background"
    ],
    "appearance": [
        "appearance", "looks", "look like", "coat",
        "color", "colour", "pattern", "fur", "size",
        "body", "eyes", "ears"
    ],
    "personality": [
        "personality", "behavior", "behaviour", "temperament",
        "friendly", "active", "calm", "affectionate",
        "playful", "social", "character"
    ],
    "grooming": [
        "groom", "brush", "brushing", "bathing",
        "bath", "hair care", "coat care", "clean"
    ],
    "care": [
        "care", "exercise", "food", "diet", "feeding",
        "water", "toys", "activity", "nutrition"
    ],
    "health_considerations": [
        "health", "disease", "condition", "medical",
        "illness", "genetic", "inherited", "disorder",
        "health problem", "health issue"
    ]
}

app = FastAPI(title="PetPassport AI Assistant")


class Question(BaseModel):
    question: str


def identify_breed(question):
    question_lower = question.lower()

    for breed in sorted(breeds, key=len, reverse=True):
        breed_name = breed.replace("_", " ").lower()

        if breed_name in question_lower:
            return breed

    return None


def identify_topic(question):
    question_lower = question.lower()
    matched_topics = []

    for field, keywords in topics.items():
        if any(keyword in question_lower for keyword in keywords):
            matched_topics.append(field)

    return matched_topics


def get_sources(breed, field):
    details = breeds[breed]

    if field == "health_considerations":
        source_ids = details.get("health_source_ids", [])
    elif field in ["origin", "appearance", "personality"]:
        source_ids = details.get("source_ids", [])
    elif field == "grooming":
        source_ids = ["VCA_GROOMING"]
    else:
        source_ids = []

    return [
        {
            "name": sources[source_id]["name"],
            "url": sources[source_id]["url"]
        }
        for source_id in source_ids
        if source_id in sources
    ]


@app.get("/")
def home():
    return {
        "message": "PetPassport AI Assistant API is running"
    }


@app.post("/ask")
def ask_question(data: Question):

    question = data.question.strip()

    if not question:
        return {
            "success": False,
            "message": "Please enter a question."
        }

    breed = identify_breed(question)

    if not breed:
        return {
            "success": False,
            "message": "Please mention a supported cat breed."
        }

    matched_topics = identify_topic(question)

    if not matched_topics:
        return {
            "success": False,
            "message": "Please ask about origin, appearance, personality, grooming, care, or health considerations."
        }

    details = breeds[breed]
    answers = []

    for field in matched_topics:
        answers.append({
            "topic": field.replace("_", " ").title(),
            "information": details.get(field, ""),
            "sources": get_sources(breed, field)
        })

    return {
        "success": True,
        "breed": breed.replace("_", " "),
        "answers": answers
    }


@app.post("/predict")
async def predict_breed(file: UploadFile = File(...)):

    try:
        image_bytes = await file.read()

        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        image = image.resize(IMAGE_SIZE)

        image_array = np.asarray(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)

        predicted_index = int(np.argmax(predictions[0]))
        confidence = float(np.max(predictions[0])) * 100

        predicted_breed = class_names[predicted_index]

        return {
            "success": True,
            "breed": predicted_breed.replace("_", " "),
            "confidence": round(confidence, 2)
        }

    except Exception:
        return {
            "success": False,
            "message": "Unable to process this image. Please upload a valid image."
        }
