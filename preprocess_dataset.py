
from pathlib import Path
from collections import Counter
from PIL import Image
import random
import csv

# Project paths
PROJECT = Path(__file__).parent

RAW = PROJECT / "dataset" / "raw"
IMAGES = RAW / "images"
ANNOTATIONS = RAW / "annotations"

PROCESSED = PROJECT / "dataset" / "processed"

TRAINVAL_FILE = ANNOTATIONS / "trainval.txt"
TEST_FILE = ANNOTATIONS / "test.txt"

# Settings
IMAGE_SIZE = (224, 224)
VALIDATION_RATIO = 0.20
RANDOM_SEED = 42

CAT_BREEDS = [
    "Abyssinian",
    "Bengal",
    "Birman",
    "Bombay",
    "British_Shorthair",
    "Egyptian_Mau",
    "Maine_Coon",
    "Persian",
    "Ragdoll",
    "Russian_Blue",
    "Siamese",
    "Sphynx"
]

# Prevent accidental overwriting
existing_images = list(PROCESSED.rglob("*.jpg"))

if existing_images:
    raise SystemExit(
        "Processed folder already contains images. "
        "Stop and check before running again."
    )

# Read official annotation files
def read_cat_images(filename):
    records = []

    with open(ANNOTATIONS / filename, "r") as file:
        for line in file:
            parts = line.strip().split()

            if len(parts) < 4:
                continue

            name = parts[0]
            species_id = parts[2]

            if species_id != "1":
                continue

            breed = name.rsplit("_", 1)[0]

            if breed in CAT_BREEDS:
                source = IMAGES / f"{name}.jpg"

                if not source.exists():
                    raise FileNotFoundError(source)

                records.append((name, breed, source))

    return records


trainval_records = read_cat_images("trainval.txt")
test_records = read_cat_images("test.txt")

# Create stratified training and validation split
rng = random.Random(RANDOM_SEED)

train_records = []
val_records = []

for breed in CAT_BREEDS:

    breed_records = [
        record for record in trainval_records
        if record[1] == breed
    ]

    rng.shuffle(breed_records)

    val_count = round(
        len(breed_records) * VALIDATION_RATIO
    )

    val_records.extend(breed_records[:val_count])
    train_records.extend(breed_records[val_count:])


# Save resized images into breed folders
def save_images(records, split):

    for name, breed, source in records:

        output_folder = PROCESSED / split / breed
        output_folder.mkdir(parents=True, exist_ok=True)

        output_path = output_folder / f"{name}.jpg"

        with Image.open(source) as image:
            image = image.convert("RGB")
            image = image.resize(
                IMAGE_SIZE,
                Image.Resampling.LANCZOS
            )
            image.save(output_path, quality=95)


print("Starting image preprocessing...")

save_images(train_records, "train")
save_images(val_records, "val")
save_images(test_records, "test")


# Save split information
csv_path = PROCESSED / "splits.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "image_name",
        "breed",
        "split",
        "original_path"
    ])

    for split, records in [
        ("train", train_records),
        ("val", val_records),
        ("test", test_records)
    ]:

        for name, breed, source in records:
            writer.writerow([
                name,
                breed,
                split,
                str(source)
            ])


# Final verification
print("\nPREPROCESSING COMPLETED")
print("-" * 45)

for split, records in [
    ("train", train_records),
    ("val", val_records),
    ("test", test_records)
]:

    print(f"\n{split.upper()}: {len(records)} images")

    counts = Counter(breed for _, breed, _ in records)

    for breed in CAT_BREEDS:
        print(f"{breed}: {counts[breed]}")

    actual_count = sum(
        1 for path in (PROCESSED / split).rglob("*.jpg")
    )

    print("Verified saved images:", actual_count)

print("\nTotal training:", len(train_records))
print("Total validation:", len(val_records))
print("Total testing:", len(test_records))

print("\nTotal processed:",
      len(train_records) + len(val_records) + len(test_records))

print("\nSplit information saved to:", csv_path)
