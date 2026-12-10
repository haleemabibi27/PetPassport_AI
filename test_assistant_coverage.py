
import subprocess
import sys
import re
from pathlib import Path

PROJECT = Path(__file__).parent
ASSISTANT_FILE = PROJECT / "breed_assistant.py"

breeds = [
    "Abyssinian",
    "Bengal",
    "Birman",
    "Bombay",
    "British Shorthair",
    "Egyptian Mau",
    "Maine Coon",
    "Persian",
    "Ragdoll",
    "Russian Blue",
    "Siamese",
    "Sphynx"
]

topics = {
    "Origin": lambda breed: f"Where did the {breed} breed originate?",
    "Appearance": lambda breed: f"What does a {breed} look like?",
    "Personality": lambda breed: f"What is the personality of a {breed}?",
    "Grooming": lambda breed: f"How do I groom a {breed}?",
    "Care": lambda breed: f"What care does a {breed} need?",
    "Health Considerations": lambda breed: (
        f"What health conditions are associated with a {breed}?"
    )
}

print("\n========== ASSISTANT COVERAGE TEST ==========\n")

passed = 0
failed = 0
failures = []

for breed in breeds:
    for expected_topic, make_question in topics.items():

        question = make_question(breed)

        result = subprocess.run(
            [sys.executable, str(ASSISTANT_FILE)],
            input=question + "\nexit\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15
        )

        output = result.stdout

        headings = re.findall(
            r"^(Origin|Appearance|Personality|Grooming|Care|Health Considerations):$",
            output,
            re.MULTILINE
        )

        correct_breed = f"Breed: {breed}" in output

        correct_topic = (
            len(headings) == 1
            and headings[0] == expected_topic
        )

        if result.returncode == 0 and correct_breed and correct_topic:
            print(f"PASS: {breed} - {expected_topic}")
            passed += 1
        else:
            print(f"FAIL: {breed} - {expected_topic}")
            failed += 1
            failures.append((breed, expected_topic, headings))

print("\n========== TEST SUMMARY ==========")
print("Total tests:", passed + failed)
print("Passed:", passed)
print("Failed:", failed)

if failures:
    print("\nFailed test details:")
    for breed, topic, headings in failures:
        print(f"- {breed} | Expected: {topic} | Found: {headings}")
