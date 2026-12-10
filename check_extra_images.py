
from pathlib import Path

project_path = Path(__file__).parent

images_path = project_path / "dataset" / "raw" / "images"
list_file = project_path / "dataset" / "raw" / "annotations" / "list.txt"

# Get all image names from the annotation file
annotated_names = set()

with open(list_file, "r") as file:
    for line in file:
        line = line.strip()

        if line and not line.startswith("#"):
            annotated_names.add(line.split()[0])

# Get all actual JPG image names
image_names = {
    image.stem
    for image in images_path.glob("*.jpg")
}

# Compare both sets
extra_images = image_names - annotated_names
missing_images = annotated_names - image_names

print("IMAGE COMPARISON")
print("-" * 40)

print("Images in folder:", len(image_names))
print("Images in annotations:", len(annotated_names))
print("Extra images:", len(extra_images))
print("Missing images:", len(missing_images))

print("\nFirst 20 extra images:")

for name in sorted(extra_images)[:20]:
    print(name)
