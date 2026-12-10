
import json
from pathlib import Path

PROJECT = Path(__file__).parent

breed_file = PROJECT / "breed_information" / "cat_breeds.json"

with open(breed_file, "r", encoding="utf-8") as file:
    breeds = json.load(file)

# CFA provides general breed profile information.
# Cornell HCM reference covers the breeds listed in its article.
hcm_breeds = [
    "Bengal",
    "British_Shorthair",
    "Maine_Coon",
    "Persian",
    "Ragdoll",
    "Sphynx"
]

for breed_name, details in breeds.items():
    details["source_ids"] = ["CFA_BREEDS"]

    if breed_name in hcm_breeds:
        details["health_source_ids"] = ["CORNELL_HCM"]
    elif breed_name == "Birman":
        details["health_source_ids"] = ["UC_DAVIS_HCM"]
    else:
        details["health_source_ids"] = []

    if breed_name == "Persian":
        details["health_source_ids"].append("CORNELL_PKD")

with open(breed_file, "w", encoding="utf-8") as file:
    json.dump(breeds, file, indent=2, ensure_ascii=False)

print("Source IDs added successfully!")

for breed_name, details in breeds.items():
    print(breed_name, "->", details["source_ids"],
          "| Health:", details["health_source_ids"])
