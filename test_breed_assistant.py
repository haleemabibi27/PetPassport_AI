
import json
from pathlib import Path

PROJECT = Path(__file__).parent

INFO_FILE = PROJECT / "breed_information" / "cat_breeds.json"
SOURCE_FILE = PROJECT / "breed_information" / "sources.json"

with open(INFO_FILE, "r", encoding="utf-8") as file:
    breeds = json.load(file)

with open(SOURCE_FILE, "r", encoding="utf-8") as file:
    source_data = json.load(file)

available_sources = {
    source["id"] for source in source_data["sources"]
}

print("\n========== BREED KNOWLEDGE BASE TEST ==========")

for breed, details in breeds.items():
    assigned_sources = (
        details.get("source_ids", [])
        + details.get("health_source_ids", [])
    )

    missing_sources = [
        source_id
        for source_id in assigned_sources
        if source_id not in available_sources
    ]

    required_fields = [
        "origin",
        "appearance",
        "personality",
        "grooming",
        "care",
        "health_considerations"
    ]

    missing_fields = [
        field for field in required_fields
        if not details.get(field)
    ]

    if missing_sources or missing_fields:
        print(f"FAIL: {breed}")
        if missing_sources:
            print("Missing sources:", missing_sources)
        if missing_fields:
            print("Missing fields:", missing_fields)
    else:
        print(f"PASS: {breed}")

print("\nTotal breeds tested:", len(breeds))
