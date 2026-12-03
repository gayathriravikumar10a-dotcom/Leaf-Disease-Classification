import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs"
GRAPH_DIR = OUTPUT_DIR / "graphs"
CM_DIR = OUTPUT_DIR / "confusion_matrices"
MODEL_DIR = PROJECT_DIR / "models"
EVALUATION_DIR = PROJECT_DIR / "evaluation"

for folder in [GRAPH_DIR, CM_DIR, MODEL_DIR, EVALUATION_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 8
SEED = 42

tf.keras.utils.set_random_seed(SEED)

print("\n========== CUSTOM CNN TRAINING ==========")
print("TensorFlow:", tf.__version__)
print("Training device: CPU")
print("Batch size:", BATCH_SIZE)
print("Maximum epochs:", EPOCHS)

# --------------------------------------------------
# 2. LOAD CLASS NAMES
# --------------------------------------------------

class_file = DATA_DIR / "class_names.json"

with open(class_file, "r", encoding="utf-8") as file:
    class_names = json.load(file)

if isinstance(class_names, dict):
    class_names = class_names.get("class_names", list(class_names.keys()))

NUM_CLASSES = len(class_names)

print("\nNumber of classes:", NUM_CLASSES)

# --------------------------------------------------
# 3. LOAD DATASETS
# --------------------------------------------------

def load_dataset(split, shuffle):
    folder = DATA_DIR / split

    if not folder.exists():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")

    dataset = tf.keras.utils.image_dataset_from_directory(
        folder,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED
    )

    return dataset.prefetch(tf.data.AUTOTUNE)


print("\nLoading training dataset...")
train_ds = load_dataset("train", True)

print("\nLoading validation dataset...")
val_ds = load_dataset("validation", False)

print("\nLoading test dataset...")
test_ds = load_dataset("test", False)

# --------------------------------------------------
# 4. CALCULATE CLASS WEIGHTS
# --------------------------------------------------

print("\nCalculating class weights...")

class_counts = np.zeros(NUM_CLASSES, dtype=np.int64)

for _, labels in train_ds:
    class_counts += np.bincount(
        labels.numpy(),
        minlength=NUM_CLASSES
    )

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_CLASSES),
    y=np.repeat(np.arange(NUM_CLASSES), class_counts)
)

class_weights = {
    index: float(weight)
    for index, weight in enumerate(weights)
}

print("Class weights calculated.")

# --------------------------------------------------
# 5. BUILD CUSTOM CNN
# --------------------------------------------------

print("\nBuilding CNN architecture...")

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10)
], name="data_augmentation")

model = tf.keras.Sequential([
    tf.keras.Input(shape=(224, 224, 3)),

    tf.keras.layers.Rescaling(1.0 / 255),

    data_augmentation,

    tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.40),

    tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
], name="Custom_CNN")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# --------------------------------------------------
# 6. CALLBACKS
# --------------------------------------------------

best_model_path = MODEL_DIR / "custom_cnn_best.keras"

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(best_model_path),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001,
        verbose=1
    )
]

# --------------------------------------------------
# 7. TRAIN MODEL
# --------------------------------------------------

print("\n========== TRAINING STARTED ==========")

start_time = time.perf_counter()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=1
)

training_time = time.perf_counter() - start_time

# Load best checkpoint
model = tf.keras.models.load_model(best_model_path)

print("\nTraining completed.")
print(f"Training time: {training_time / 60:.2f} minutes")

# Save final history
history_df = pd.DataFrame(history.history)
history_df.to_csv(
    EVALUATION_DIR / "cnn_training_history.csv",
    index=False
)

# --------------------------------------------------
# 8. TRAINING GRAPHS
# --------------------------------------------------

plt.figure(figsize=(10, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Custom CNN - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(GRAPH_DIR / "cnn_accuracy.png", dpi=300)
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Custom CNN - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(GRAPH_DIR / "cnn_loss.png", dpi=300)
plt.close()

print("Training graphs saved.")

# --------------------------------------------------
# 9. TEST EVALUATION
# --------------------------------------------------

print("\n========== TEST SET EVALUATION ==========")

y_true = np.concatenate([
    labels.numpy()
    for _, labels in test_ds
])

# Warm-up before measuring inference speed
for images, _ in test_ds.take(1):
    model(images, training=False)

inference_start = time.perf_counter()

probabilities = model.predict(test_ds, verbose=1)

inference_time = time.perf_counter() - inference_start

y_pred = np.argmax(probabilities, axis=1)

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(
    y_true, y_pred, average="macro", zero_division=0
)
recall = recall_score(
    y_true, y_pred, average="macro", zero_division=0
)
f1 = f1_score(
    y_true, y_pred, average="macro", zero_division=0
)

inference_ms_per_image = (
    inference_time / len(y_true)
) * 1000

print("\nCUSTOM CNN RESULTS")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall: {recall:.4f}")
print(f"Macro F1-score: {f1:.4f}")
print(f"Training time: {training_time / 60:.2f} minutes")
print(f"Inference time: {inference_ms_per_image:.3f} ms/image")

# --------------------------------------------------
# 10. CLASSIFICATION REPORT
# --------------------------------------------------

report = classification_report(
    y_true,
    y_pred,
    labels=np.arange(NUM_CLASSES),
    target_names=class_names,
    zero_division=0
)

print("\nCLASSIFICATION REPORT\n")
print(report)

(EVALUATION_DIR / "cnn_classification_report.txt").write_text(
    report,
    encoding="utf-8"
)

# --------------------------------------------------
# 11. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(NUM_CLASSES)
)

plt.figure(figsize=(20, 17))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("Custom CNN - Confusion Matrix")
plt.colorbar()

positions = np.arange(NUM_CLASSES)
plt.xticks(positions, class_names, rotation=90, fontsize=6)
plt.yticks(positions, class_names, fontsize=6)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    CM_DIR / "cnn_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# --------------------------------------------------
# 12. SAVE METRICS
# --------------------------------------------------

metrics = {
    "model": "Custom CNN",
    "number_of_classes": NUM_CLASSES,
    "training_images": int(class_counts.sum()),
    "test_images": int(len(y_true)),
    "accuracy": float(accuracy),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1_score": float(f1),
    "training_time_seconds": float(training_time),
    "inference_time_seconds": float(inference_time),
    "inference_ms_per_image": float(inference_ms_per_image),
    "epochs_completed": len(history.history["loss"])
}

with open(
    EVALUATION_DIR / "cnn_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

pd.DataFrame([metrics]).to_csv(
    EVALUATION_DIR / "cnn_metrics.csv",
    index=False
)

print("\n========== CNN TRAINING COMPLETED ==========")
print("Best model:", best_model_path)
print("Metrics:", EVALUATION_DIR / "cnn_metrics.json")
print("Classification report:", EVALUATION_DIR / "cnn_classification_report.txt")
print("Graphs:", GRAPH_DIR)
print("Confusion matrix:", CM_DIR)
