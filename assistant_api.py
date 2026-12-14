
import json
import os
import time
from pathlib import Path
from io import BytesIO
from functools import lru_cache

import numpy as np
from PIL import Image, UnidentifiedImageError

from tensorflow.keras.models import load_model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions
)

from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from google import genai


PROJECT = Path(__file__).parent

INFO_FILE = PROJECT / "breed_information" / "cat_breeds.json"
SOURCE_FILE = PROJECT / "breed_information" / "sources.json"

MODEL_FILE = PROJECT / "models" / "best_model.keras"
CLASS_FILE = PROJECT / "models" / "class_names.json"

IMAGE_SIZE = (224, 224)

# Gemini configuration
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_TIMEOUT = 20
MAX_ATTEMPTS = 2

# Image validation configuration
CAT_IMAGE_THRESHOLD = 0.10

# ImageNet cat-related class IDs
CAT_LABELS = {
    "n02123045",  # Tabby
    "n02123159",  # Tiger cat
    "n02123394",  # Persian cat
    "n02123597",  # Siamese cat
    "n02124075",  # Egyptian cat
    "n02121620",  # Domestic cat
    "n02123394",  # Persian cat
    "n02124075",  # Egyptian cat
}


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


# Load trained breed classification model
model = load_model(MODEL_FILE)


# Load image validation model only when needed
@lru_cache(maxsize=1)
def get_image_validator():
    return MobileNetV2(weights="imagenet")


def is_cat_image(image):
    """
    Performs preliminary cat-image screening.
    Returns True when the image has sufficient cat-related
    ImageNet prediction confidence.
    """

    validator = get_image_validator()

    validation_image = image.copy().convert("RGB")
    validation_image = validation_image.resize((224, 224))

    image_array = np.asarray(
        validation_image,
        dtype=np.float32
    )

    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array)

    predictions = validator.predict(
        image_array,
        verbose=0
    )

    results = decode_predictions(
        predictions,
        top=1000
    )[0]

    cat_score = sum(
        float(score)
        for class_id, label, score in results
        if class_id in CAT_LABELS
    )

    print("Cat validation score:", cat_score)

    return cat_score >= CAT_IMAGE_THRESHOLD


# Topic keywords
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


# Identify breed mentioned in question
def identify_breed(question):

    question_lower = question.lower()

    for breed in sorted(breeds, key=len, reverse=True):

        breed_name = breed.replace("_", " ").lower()

        if breed_name in question_lower:
            return breed

    return None


# Identify requested information topics
def identify_topic(question):

    question_lower = question.lower()
    matched_topics = []

    for field, keywords in topics.items():

        if any(keyword in question_lower for keyword in keywords):
            matched_topics.append(field)

    return matched_topics


# Retrieve relevant sources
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


# Generate an answer using Gemini with retry
def generate_llm_answer(question, breed, context, source_list):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key is not configured.")

    client = genai.Client(api_key=api_key)

    prompt = f"""
You are PetPassport AI, a helpful cat breed information assistant.

Answer the user's question using ONLY the retrieved information
provided below.

Instructions:
1. Explain information in simple, natural language.
2. Do not invent facts or add unsupported information.
3. Do not use outside knowledge.
4. If the retrieved information does not contain an answer,
   clearly say that the information is not available.
5. Do not diagnose diseases or prescribe medication.
6. Keep the answer clear, relevant and concise.
7. Do not invent sources or references.

CAT BREED:
{breed}

RETRIEVED BREED INFORMATION:
{json.dumps(context, ensure_ascii=False, indent=2)}

AVAILABLE SOURCES:
{json.dumps(source_list, ensure_ascii=False, indent=2)}

USER QUESTION:
{question}

Write a helpful answer based on the retrieved information.
"""

    last_error = None

    for attempt in range(MAX_ATTEMPTS):

        try:

            response = client.interactions.create(
                model=GEMINI_MODEL,
                input=prompt,
                store=False,
                timeout=GEMINI_TIMEOUT
            )

            answer = response.output_text

            if not answer:
                raise ValueError("Gemini returned an empty response.")

            return answer

        except Exception as error:

            last_error = error
            error_message = str(error).lower()

            temporary_error = any(
                code in error_message
                for code in ["429", "500", "502", "503", "504"]
            )

            if temporary_error and attempt < MAX_ATTEMPTS - 1:

                print("Gemini temporarily unavailable. Retrying...")
                time.sleep(2)
                continue

            raise last_error


@app.get("/")
def home():

    return {
        "message": "PetPassport AI Assistant API is running"
    }


# Breed Information Assistant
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
            "message": (
                "Please ask about origin, appearance, personality, "
                "grooming, care, or health considerations."
            )
        }

    details = breeds[breed]

    context = {}
    all_sources = []

    for field in matched_topics:

        information = details.get(field, "")

        if information:
            context[field] = information

        field_sources = get_sources(breed, field)

        for source in field_sources:

            if source not in all_sources:
                all_sources.append(source)

    if not context:

        return {
            "success": False,
            "message": "No information is available for this topic."
        }

    try:

        llm_answer = generate_llm_answer(
            question,
            breed.replace("_", " "),
            context,
            all_sources
        )

        return {
            "success": True,
            "breed": breed.replace("_", " "),
            "llm_used": True,
            "answers": [
                {
                    "topic": "AI-generated answer",
                    "information": llm_answer,
                    "sources": all_sources
                }
            ]
        }

    except Exception as error:

        print("Gemini API error:", error)

        answers = []

        for field in matched_topics:

            information = details.get(field, "")

            if information:

                answers.append({
                    "topic": field.replace("_", " ").title(),
                    "information": information,
                    "sources": get_sources(breed, field)
                })

        return {
            "success": True,
            "breed": breed.replace("_", " "),
            "llm_used": False,
            "answers": answers
        }


# Cat Breed Classification
@app.post("/predict")
async def predict_breed(file: UploadFile = File(...)):

    try:

        image_bytes = await file.read()

        if not image_bytes:
            return {
                "success": False,
                "message": "The uploaded image is empty."
            }

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        # STEP 1: Validate that the uploaded image is cat-related
        if not is_cat_image(image):

            return {
                "success": False,
                "message": (
                    "Invalid image. Please upload a clear photo "
                    "of a cat for breed classification."
                )
            }

        # STEP 2: Resize image for breed classification
        image = image.resize(IMAGE_SIZE)

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # STEP 3: Predict cat breed
        predictions = model.predict(
            image_array,
            verbose=0
        )

        predicted_index = int(
            np.argmax(predictions[0])
        )

        confidence = float(
            np.max(predictions[0])
        ) * 100

        predicted_breed = class_names[predicted_index]

        return {
            "success": True,
            "breed": predicted_breed.replace("_", " "),
            "confidence": round(confidence, 2)
        }

    except UnidentifiedImageError:

        return {
            "success": False,
            "message": "Invalid image file. Please upload a valid cat photo."
        }

    except Exception as error:

        print("Prediction error:", error)

        return {
            "success": False,
            "message": (
                "Unable to process this image. "
                "Please upload a valid image."
            )
        }
