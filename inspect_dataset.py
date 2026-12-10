
from pathlib import Path
from collections import Counter

# Dataset paths
project_path = Path(__file__).parent
raw_path = project_path / "dataset" / "raw"

images_path = raw_path / "images"
annotations_path = raw_path / "annotations"

list_file = annotations_path / "list.txt"

# Check folders and files
print("DATASET VERIFICATION")
print("-" * 40)

print("Images folder exists:", images_path.exists())
print("Annotations folder exists:", annotations_path.exists())
print("Annotation list exists:", list_file.exists())

# Count image files
image_files = list(images_path.glob("*.jpg"))
print("\nTotal image files:", len(image_files))

# Read official annotation list
breed_counts = Counter()
species_counts = Counter()
cat_images = []

with open(list_file, "r") as file:
    for line in file:
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        parts = line.split()

        if len(parts) < 4:
            continue

        image_name = parts[0]
        species_id = parts[2]

        species_counts[species_id] += 1

        # Species ID 1 represents cats
        if species_id == "1":
            breed = image_name.rsplit("_", 1)[0]
            breed_counts[breed] += 1
            cat_images.append(image_name)

print("\nSPECIES DISTRIBUTION")
print("-" * 40)

print("Cats:", species_counts["1"])
print("Dogs:", species_counts["2"])

print("\nCAT BREED DISTRIBUTION")
print("-" * 40)

for breed, count in sorted(breed_counts.items()):
    print(f"{breed}: {count}")

print("\nTotal cat breeds:", len(breed_counts))
print("Total annotated cat images:", len(cat_images))

# Check missing cat images
missing = [
    name for name in cat_images
    if not (images_path / f"{name}.jpg").exists()
]

print("\nMissing cat images:", len(missing))

print("\nVerification completed!")
