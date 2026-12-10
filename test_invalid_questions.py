
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).parent
ASSISTANT_FILE = PROJECT / "breed_assistant.py"

tests = [
    {
        "name": "Empty question",
        "question": "",
        "expected": "Please enter a question."
    },
    {
        "name": "Unsupported breed",
        "question": "What does a Golden Retriever look like?",
        "expected": "Please mention a supported cat breed"
    },
    {
        "name": "Unknown topic with supported breed",
        "question": "What is the price of a Bengal cat?",
        "expected": "Please rephrase your question."
    },
    {
        "name": "Random text without breed",
        "question": "Hello spaceship banana",
        "expected": "Please mention a supported cat breed"
    },
    {
        "name": "Question without breed",
        "question": "What is the best cat food?",
        "expected": "Please mention a supported cat breed"
    },
    {
        "name": "Random text containing a breed",
        "question": "Bengal banana spaceship",
        "expected": "Please rephrase your question."
    }
]

print("\n========== INVALID INPUT TESTS ==========\n")

passed = 0
failed = 0

for test in tests:

    result = subprocess.run(
        [sys.executable, str(ASSISTANT_FILE)],
        input=test["question"] + "\nexit\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15
    )

    output = result.stdout

    if result.returncode == 0 and test["expected"] in output:
        print("PASS:", test["name"])
        passed += 1
    else:
        print("FAIL:", test["name"])
        print("Expected:", test["expected"])
        print("Actual output:\n", output)
        failed += 1

print("\n========== TEST SUMMARY ==========")
print("Total tests:", len(tests))
print("Passed:", passed)
print("Failed:", failed)
