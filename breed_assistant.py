
import json
from pathlib import Path

PROJECT = Path(__file__).parent

INFO_FILE = PROJECT / "breed_information" / "cat_breeds.json"
SOURCE_FILE = PROJECT / "breed_information" / "sources.json"

# Load breed information
with open(INFO_FILE, "r", encoding="utf-8") as file:
    breeds = json.load(file)

# Load sources
with open(SOURCE_FILE, "r", encoding="utf-8") as file:
    source_data = json.load(file)

sources = {
    source["id"]: source
    for source in source_data["sources"]
}

# Map different question expressions to information sections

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


def display_information(breed_key, selected_fields):

    details = breeds[breed_key]

    print("\nBreed:", breed_key.replace("_", " "))

    for field in selected_fields:

        value = details.get(field)

        if not value:
            continue

        print(f"\n{field.replace('_', ' ').title()}:")
        print(value)

        # Select relevant source IDs
        if field == "health_considerations":
            source_ids = details.get("health_source_ids", [])

        elif field in ["origin", "appearance", "personality"]:
            source_ids = details.get("source_ids", [])

        elif field == "grooming":
            source_ids = ["VCA_GROOMING"]

        else:
            source_ids = []

        # Display sources
        if source_ids:
            print("\nSources:")

            for source_id in source_ids:

                source = sources.get(source_id)

                if source:
                    print("-", source["name"])
                    print(source["url"])

        else:
            print("\nNo specific source assigned to this section yet.")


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


print("\n========== PETPASSPORT BREED ASSISTANT ==========")
print("Ask questions about any of these breeds:")

for breed in breeds:
    print("-", breed.replace("_", " "))

print("\nExamples:")
print("- What does a Bengal look like?")
print("- Is a Persian cat friendly?")
print("- What health conditions can a Maine Coon inherit?")
print("- How should I groom a Sphynx?")

while True:

    question = input("\nAsk your question (or 'exit'): ").strip()

    if question.lower() == "exit":
        print("Assistant closed.")
        break

    if not question:
        print("Please enter a question.")
        continue

    # Identify breed
    matched_breed = identify_breed(question)

    if not matched_breed:
        print("Please mention a supported cat breed in your question.")
        continue

        # Identify requested topics
    matched_topics = identify_topic(question)

    if matched_topics:
        display_information(matched_breed, matched_topics)

    else:
        print("\nI can answer questions about:")
        print("- Origin")
        print("- Appearance")
        print("- Personality")
        print("- Grooming")
        print("- Care")
        print("- Health considerations")
        print("\nPlease rephrase your question.")

print("\nThank you for using PetPassport AI!")
