
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import random

PROJECT = Path(__file__).parent
DATASET = PROJECT / "dataset" / "processed"

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay",
    "British_Shorthair", "Egyptian_Mau", "Maine_Coon",
    "Persian", "Ragdoll", "Russian_Blue", "Siamese", "Sphynx"
]

random.seed(42)

fig = plt.figure(figsize=(16, 15))

# Three groups, each with an image row and a label row
grid = fig.add_gridspec(
    6, 4,
    height_ratios=[5, 0.7, 5, 0.7, 5, 0.7],
    hspace=0.15,
    wspace=0.2
)

for i, breed in enumerate(breeds):

    row = (i // 4) * 2
    col = i % 4

    image_ax = fig.add_subplot(grid[row, col])
    label_ax = fig.add_subplot(grid[row + 1, col])

    folder = DATASET / "train" / breed
    images = list(folder.glob("*.jpg"))

    image_path = random.choice(images)

    with Image.open(image_path) as image:
        image_ax.imshow(image)

    image_ax.axis("off")

    label_ax.text(
        0.5, 0.5,
        breed.replace("_", " "),
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold"
    )

    label_ax.axis("off")

fig.suptitle(
    "PetPassport AI - Cat Breed Dataset",
    fontsize=18,
    fontweight="bold",
    y=0.98
)

output_path = PROJECT / "results" / "dataset_samples.png"

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

print("All 12 breed labels saved successfully.")
print("Saved at:", output_path)

plt.show()
