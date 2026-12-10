
from pathlib import Path
from collections import Counter

project_path = Path(__file__).parent
annotations_path = project_path / "dataset" / "raw" / "annotations"
images_path = project_path / "dataset" / "raw" / "images"

def read_split(filename):
    records = []

    with open(annotations_path / filename, "r") as file:
        for line in file:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split()

            if len(parts) >= 4:
                name = parts[0]
                species_id = parts[2]

                if species_id == "1":
                    breed = name.rsplit("_", 1)[0]
                    records.append((name, breed))

    return records


trainval = read_split("trainval.txt")
test = read_split("test.txt")

trainval_names = {name for name, breed in trainval}
test_names = {name for name, breed in test}

print("OFFICIAL SPLIT VERIFICATION")
print("-" * 40)

print("Cat images in trainval:", len(trainval))
print("Cat images in test:", len(test))

print("\nBreed distribution in trainval:")

for breed, count in sorted(Counter(b for _, b in trainval).items()):
    print(f"{breed}: {count}")

print("\nBreed distribution in test:")

for breed, count in sorted(Counter(b for _, b in test).items()):
    print(f"{breed}: {count}")

print("\nMissing trainval images:",
      sum(not (images_path / f"{name}.jpg").exists()
          for name in trainval_names))

print("Missing test images:",
      sum(not (images_path / f"{name}.jpg").exists()
          for name in test_names))

print("Overlapping images:", len(trainval_names & test_names))

print("\nSplit verification completed!")
