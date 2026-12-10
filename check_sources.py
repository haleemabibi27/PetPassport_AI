import json
import requests
from pathlib import Path

file_path = Path(__file__).parent / "breed_information" / "sources.json"

with open(file_path, encoding="utf-8") as file:
    data = json.load(file)

print("\n========== SOURCE URL TEST ==========\n")

for source in data["sources"]:
    try:
        response = requests.get(
            source["url"],
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        status = "PASS" if response.status_code < 400 else "CHECK"

        print(f"{status}: {source['name']} - HTTP {response.status_code}")

    except requests.RequestException as error:
        print(f"CHECK: {source['name']} - {error}")
        