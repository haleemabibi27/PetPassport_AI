
from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

TRAIN_DIR = PROJECT_DIR / "dataset" / "processed" / "train"
TEST_DIR = PROJECT_DIR / "dataset" / "processed" / "test"

MODEL_PATH = PROJECT_DIR / "models" / "best_model.keras"
CLASS_PATH = PROJECT_DIR / "models" / "class_names.json"

RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# --------------------------------------------------
# 2. LOAD AND VERIFY CLASS NAMES
# --------------------------------------------------

print("Loading class names...")

with open(CLASS_PATH, "r") as file:
    saved_classes = json.load(file)

if isinstance(saved_classes, list):
    class_names = saved_classes

elif isinstance(saved_classes, dict):
    if "class_names" in saved_classes:
        class_names = saved_classes["class_names"]
    else:
        class_names = sorted(
            saved_classes,
            key=lambda name: saved_classes[name]
        )
else:
    raise ValueError("Unexpected class_names.json format.")

folder_classes = sorted(
    folder.name for folder in TRAIN_DIR.iterdir()
    if folder.is_dir()
)

if class_names != folder_classes:
    raise ValueError(
        "Class names do not match training folders. "
        "Check class_names.json before evaluation."
    )

print("Classes:", class_names)
print("Total classes:", len(class_names))

# --------------------------------------------------
# 3. LOAD TEST DATASET
# --------------------------------------------------

print("\nLoading test dataset...")

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="int",
    class_names=class_names,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Test images:", len(test_ds.file_paths))

# --------------------------------------------------
# 4. LOAD TRAINED MODEL
# --------------------------------------------------

print("\nLoading MobileNetV2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

# --------------------------------------------------
# 5. GENERATE PREDICTIONS
# --------------------------------------------------

print("\nGenerating predictions...")

probabilities = model.predict(test_ds)

y_pred = np.argmax(probabilities, axis=1)

y_true = np.concatenate([
    labels.numpy()
    for images, labels in test_ds
])

confidence = np.max(probabilities, axis=1)

# --------------------------------------------------
# 6. MODEL ACCURACY
# --------------------------------------------------

test_accuracy = accuracy_score(y_true, y_pred)

print("\n========== MODEL RESULTS ==========")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# --------------------------------------------------
# 7. MAJORITY-CLASS BASELINE
# --------------------------------------------------

print("\nCalculating majority-class baseline...")

train_counts = {
    breed: sum(
        1 for image in (TRAIN_DIR / breed).iterdir()
        if image.is_file()
        and image.suffix.lower() in
        [".jpg", ".jpeg", ".png"]
    )
    for breed in class_names
}

majority_breed = max(
    train_counts,
    key=train_counts.get
)

majority_index = class_names.index(majority_breed)

baseline_predictions = np.full(
    len(y_true),
    majority_index
)

baseline_accuracy = accuracy_score(
    y_true,
    baseline_predictions
)

print("Most common training breed:", majority_breed)
print(f"Baseline Accuracy: {baseline_accuracy * 100:.2f}%")

print(
    f"Improvement over baseline: "
    f"{(test_accuracy - baseline_accuracy) * 100:.2f} "
    "percentage points"
)

# --------------------------------------------------
# 8. CLASSIFICATION REPORT
# --------------------------------------------------

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

print(report_df.round(4))

report_df.to_csv(
    RESULTS_DIR / "classification_report.csv"
)

# --------------------------------------------------
# 9. CONFUSION MATRIX
# --------------------------------------------------

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=range(len(class_names))
)

fig, ax = plt.subplots(figsize=(13, 11))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    values_format="d"
)

ax.set_title("MobileNetV2 - Cat Breed Confusion Matrix")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close(fig)

# --------------------------------------------------
# 10. SAVE INDIVIDUAL PREDICTIONS
# --------------------------------------------------

prediction_df = pd.DataFrame({
    "image": test_ds.file_paths,
    "actual_breed": [
        class_names[i] for i in y_true
    ],
    "predicted_breed": [
        class_names[i] for i in y_pred
    ],
    "confidence": confidence,
    "correct": y_true == y_pred
})

prediction_df.to_csv(
    RESULTS_DIR / "test_predictions.csv",
    index=False
)

# --------------------------------------------------
# 11. ERROR ANALYSIS
# --------------------------------------------------

errors = prediction_df[
    prediction_df["correct"] == False
]

print("\n========== ERROR ANALYSIS ==========")

print("Total incorrect predictions:", len(errors))

print("\nFirst 20 incorrect predictions:")

print(
    errors.head(20).to_string(index=False)
)

errors.to_csv(
    RESULTS_DIR / "misclassified_images.csv",
    index=False
)

# --------------------------------------------------
# 12. SAVE SUMMARY
# --------------------------------------------------

summary = {
    "test_accuracy": float(test_accuracy),
    "baseline_accuracy": float(baseline_accuracy),
    "majority_class": majority_breed,
    "total_test_images": len(y_true),
    "incorrect_predictions": len(errors),
    "macro_precision": float(report["macro avg"]["precision"]),
    "macro_recall": float(report["macro avg"]["recall"]),
    "macro_f1": float(report["macro avg"]["f1-score"])
}

with open(
    RESULTS_DIR / "evaluation_summary.json",
    "w"
) as file:
    json.dump(summary, file, indent=4)

print("\n========== EVALUATION COMPLETED ==========")

print("All results saved in:", RESULTS_DIR)
