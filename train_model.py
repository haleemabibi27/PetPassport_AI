
from pathlib import Path
import json
import csv
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT = Path(__file__).parent

DATASET = PROJECT / "dataset" / "processed"
TRAIN_DIR = DATASET / "train"
VAL_DIR = DATASET / "val"

MODEL_DIR = PROJECT / "models"
RESULTS_DIR = PROJECT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42

STAGE1_EPOCHS = 8
STAGE2_EPOCHS = 5

tf.keras.utils.set_random_seed(SEED)

# --------------------------------------------------
# 2. LOAD TRAINING AND VALIDATION DATA
# --------------------------------------------------

print("\nLoading dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("\nDetected classes:", class_names)
print("Number of classes:", num_classes)

if num_classes != 12:
    raise ValueError("Expected exactly 12 cat breeds.")

if val_ds.class_names != class_names:
    raise ValueError("Training and validation classes do not match.")

# Save class names
with open(MODEL_DIR / "class_names.json", "w") as file:
    json.dump(class_names, file, indent=4)

# Optimize data loading without storing the entire
# dataset in RAM.
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# --------------------------------------------------
# 3. DATA AUGMENTATION
# --------------------------------------------------

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10)
], name="data_augmentation")

# --------------------------------------------------
# 4. LOAD PRETRAINED MOBILENETV2
# --------------------------------------------------

print("\nLoading pretrained MobileNetV2...")

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers initially
base_model.trainable = False

# --------------------------------------------------
# 5. BUILD CLASSIFICATION MODEL
# --------------------------------------------------

inputs = layers.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)

# Convert pixel values from 0-255 to -1 to 1
x = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

print("\nMODEL SUMMARY")
model.summary()

# --------------------------------------------------
# 6. STAGE 1: TRAIN CLASSIFICATION HEAD
# --------------------------------------------------

print("\nSTAGE 1: Training classification head")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

checkpoint_path = MODEL_DIR / "best_model.keras"

callbacks_stage1 = [
    ModelCheckpoint(
        checkpoint_path,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
]

history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE1_EPOCHS,
    callbacks=callbacks_stage1
)

# --------------------------------------------------
# 7. STAGE 2: FINE-TUNING
# --------------------------------------------------

print("\nSTAGE 2: Fine-tuning MobileNetV2")

base_model.trainable = True

# Freeze earlier layers and fine-tune last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_stage2 = [
    ModelCheckpoint(
        checkpoint_path,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )
]

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE2_EPOCHS,
    callbacks=callbacks_stage2
)

# --------------------------------------------------
# 8. SAVE FINAL MODEL
# --------------------------------------------------

model.save(MODEL_DIR / "final_model.keras")

print("\nModel saved successfully!")

# --------------------------------------------------
# 9. SAVE TRAINING HISTORY
# --------------------------------------------------

history_file = RESULTS_DIR / "training_history.csv"

with open(history_file, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "stage",
        "epoch",
        "accuracy",
        "val_accuracy",
        "loss",
        "val_loss"
    ])

    for stage, history in [
        ("feature_extraction", history1),
        ("fine_tuning", history2)
    ]:

        for i in range(len(history.history["accuracy"])):

            writer.writerow([
                stage,
                i + 1,
                history.history["accuracy"][i],
                history.history["val_accuracy"][i],
                history.history["loss"][i],
                history.history["val_loss"][i]
            ])

print("Training history saved:", history_file)

print("\nTRAINING COMPLETED!")
print("Best checkpoint:", checkpoint_path)
print("Final model:", MODEL_DIR / "final_model.keras")
