
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT = Path(__file__).resolve().parent

CSV_PATH = PROJECT / "results" / "misclassified_images.csv"
OUTPUT_PATH = PROJECT / "results" / "error_analysis_samples.png"

# --------------------------------------------------
# 2. CHECK INPUT FILE
# --------------------------------------------------

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Misclassified images CSV not found: {CSV_PATH}"
    )

df = pd.read_csv(CSV_PATH)

required_columns = [
    "image",
    "actual_breed",
    "predicted_breed",
    "confidence"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

# --------------------------------------------------
# 3. SELECT 10 MISCLASSIFIED EXAMPLES
# --------------------------------------------------

pairs = [
    ("Birman", "Ragdoll"),
    ("Ragdoll", "Birman"),
    ("Bengal", "Egyptian_Mau"),
    ("Egyptian_Mau", "Bengal"),
    ("British_Shorthair", "Russian_Blue"),
    ("Russian_Blue", "British_Shorthair"),
    ("Persian", "Ragdoll"),
    ("Persian", "Maine_Coon"),
    ("Abyssinian", "Russian_Blue"),
    ("Siamese", "Birman")
]

selected = []

for actual, predicted in pairs:

    examples = df[
        (df["actual_breed"] == actual) &
        (df["predicted_breed"] == predicted)
    ]

    if not examples.empty:
        selected.append(examples.iloc[0])

print("\nSelected examples:", len(selected))

if not selected:
    raise ValueError("No matching misclassified examples found.")

# --------------------------------------------------
# 4. CREATE VISUALIZATION
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 5,
    figsize=(20, 10)
)

axes = axes.flatten()

# --------------------------------------------------
# 5. DISPLAY SELECTED IMAGES
# --------------------------------------------------

for ax, row in zip(axes, selected):

    image_path = Path(row["image"])

    if not image_path.exists():
        ax.set_title("Image not found")
        ax.axis("off")
        continue

    image = Image.open(image_path).convert("RGB")

    ax.imshow(image)

    ax.set_title(
        f"Actual: {row['actual_breed']}\n"
        f"Predicted: {row['predicted_breed']}\n"
        f"Confidence: {row['confidence']:.2%}",
        fontsize=9,
        pad=8
    )

    ax.axis("off")

# Hide unused spaces if fewer than 10 examples exist
for ax in axes[len(selected):]:
    ax.axis("off")

# --------------------------------------------------
# 6. FINAL FORMATTING
# --------------------------------------------------

plt.suptitle(
    "Visual Analysis of Misclassified Cat Breeds",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(pad=2.0)

# --------------------------------------------------
# 7. SAVE IMAGE
# --------------------------------------------------

plt.savefig(
    OUTPUT_PATH,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\n========== ERROR ANALYSIS COMPLETED ==========")
print("Total examples displayed:", len(selected))
print("Image saved successfully:")
print(OUTPUT_PATH)
