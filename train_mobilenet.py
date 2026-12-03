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
FEATURE_DIR = OUTPUT_DIR / "mobilenet_features"

for folder in [GRAPH_DIR, CM_DIR, MODEL_DIR, EVALUATION_DIR, FEATURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15
SEED = 42
FEATURE_SIZE = 1280

tf.keras.utils.set_random_seed(SEED)

print("\n========== MOBILENETV2 TRANSFER LEARNING ==========")
print("TensorFlow:", tf.__version__)
print("Device: CPU")
print("Batch size:", BATCH_SIZE)

# --------------------------------------------------
# 2. LOAD CLASS NAMES
# --------------------------------------------------

with open(DATA_DIR / "class_names.json", "r", encoding="utf-8") as file:
    class_names = json.load(file)

if isinstance(class_names, dict):
    class_names = class_names.get("class_names", list(class_names.keys()))

NUM_CLASSES = len(class_names)

print("Number of classes:", NUM_CLASSES)

# --------------------------------------------------
# 3. COUNT IMAGES AND LOAD DATASETS
# --------------------------------------------------

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def count_images(split):
    folder = DATA_DIR / split
    return sum(
        1 for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
    )

def load_dataset(split):
    folder = DATA_DIR / split

    return tf.keras.utils.image_dataset_from_directory(
        folder,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    ).prefetch(tf.data.AUTOTUNE)

splits = ["train", "validation", "test"]
datasets = {}
image_counts = {}

for split in splits:
    image_counts[split] = count_images(split)
    datasets[split] = load_dataset(split)
    print(f"{split}: {image_counts[split]} images")

# --------------------------------------------------
# 4. LOAD PRETRAINED MOBILENETV2
# --------------------------------------------------

print("\nLoading ImageNet pretrained MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

print("Pretrained MobileNetV2 loaded.")
print("Backbone parameters:", base_model.count_params())

# --------------------------------------------------
# 5. FEATURE EXTRACTION
# --------------------------------------------------

print("\n========== FEATURE EXTRACTION ==========")

feature_extractor = tf.keras.Model(
    inputs=base_model.input,
    outputs=tf.keras.layers.GlobalAveragePooling2D()(
        base_model.output
    )
)

def extract_features(split):
    count = image_counts[split]

    feature_path = FEATURE_DIR / f"{split}_features.npy"
    label_path = FEATURE_DIR / f"{split}_labels.npy"

    features = np.lib.format.open_memmap(
        feature_path,
        mode="w+",
        dtype=np.float32,
        shape=(count, FEATURE_SIZE)
    )

    labels_array = np.lib.format.open_memmap(
        label_path,
        mode="w+",
        dtype=np.int32,
        shape=(count,)
    )

    index = 0

    for batch_number, (images, labels) in enumerate(datasets[split], start=1):
        # MobileNetV2 expects pixel values in [-1, 1]
        processed_images = tf.keras.applications.mobilenet_v2.preprocess_input(
            images
        )

        batch_features = feature_extractor(
            processed_images,
            training=False
        ).numpy()

        batch_labels = labels.numpy()
        batch_size = len(batch_labels)

        features[index:index + batch_size] = batch_features
        labels_array[index:index + batch_size] = batch_labels

        index += batch_size

        if batch_number % 100 == 0:
            print(f"{split}: processed {index}/{count} images")

    if index != count:
        raise ValueError(
            f"{split}: expected {count} images, extracted {index}"
        )

    features.flush()
    labels_array.flush()

    print(f"{split}: feature extraction completed ({index} images)")

    return feature_path, label_path


feature_extraction_start = time.perf_counter()

feature_paths = {}

for split in splits:
    feature_paths[split] = extract_features(split)

feature_extraction_time = (
    time.perf_counter() - feature_extraction_start
)

print(
    f"\nTotal feature extraction time: "
    f"{feature_extraction_time / 60:.2f} minutes"
)

# --------------------------------------------------
# 6. LOAD CACHED FEATURES
# --------------------------------------------------

X_train = np.load(feature_paths["train"][0], mmap_mode="r")
y_train = np.load(feature_paths["train"][1], mmap_mode="r")

X_val = np.load(feature_paths["validation"][0], mmap_mode="r")
y_val = np.load(feature_paths["validation"][1], mmap_mode="r")

X_test = np.load(feature_paths["test"][0], mmap_mode="r")
y_test = np.load(feature_paths["test"][1], mmap_mode="r")

print("\nFeature shapes:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# --------------------------------------------------
# 7. CLASS WEIGHTS
# --------------------------------------------------

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_CLASSES),
    y=np.asarray(y_train)
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(class_weights_array)
}

print("Class weights calculated.")

# --------------------------------------------------
# 8. BUILD CLASSIFICATION HEAD
# --------------------------------------------------

print("\nBuilding classification head...")

head = tf.keras.Sequential([
    tf.keras.Input(shape=(FEATURE_SIZE,)),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.40),
    tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
], name="MobileNetV2_Classifier")

head.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

head.summary()

# --------------------------------------------------
# 9. TRAIN CLASSIFICATION HEAD
# --------------------------------------------------

print("\n========== CLASSIFIER TRAINING STARTED ==========")

best_head_path = MODEL_DIR / "mobilenet_head_best.keras"

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(best_head_path),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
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

head_training_start = time.perf_counter()

history = head.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=64,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

head_training_time = time.perf_counter() - head_training_start

head = tf.keras.models.load_model(best_head_path)

# --------------------------------------------------
# 10. BUILD COMPLETE MODEL FOR FUTURE PREDICTIONS
# --------------------------------------------------

print("\nBuilding complete MobileNetV2 model...")

image_input = tf.keras.Input(shape=(224, 224, 3))

normalized = tf.keras.layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1.0,
    name="mobilenet_preprocessing"
)(image_input)

feature_maps = base_model(normalized, training=False)

pooled = tf.keras.layers.GlobalAveragePooling2D(
    name="global_average_pooling"
)(feature_maps)

dense_layer = tf.keras.layers.Dense(
    256,
    activation="relu",
    name="classifier_dense"
)(pooled)

dropout_layer = tf.keras.layers.Dropout(
    0.40,
    name="classifier_dropout"
)(dense_layer)

predictions = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation="softmax",
    name="classifier_predictions"
)(dropout_layer)

full_model = tf.keras.Model(
    inputs=image_input,
    outputs=predictions,
    name="MobileNetV2_Leaf_Disease_Classifier"
)

# Copy trained classifier weights
full_model.get_layer("classifier_dense").set_weights(
    head.layers[0].get_weights()
)

full_model.get_layer("classifier_predictions").set_weights(
    head.layers[2].get_weights()
)

full_model.trainable = False

full_model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

full_model_path = MODEL_DIR / "mobilenetv2_best.keras"
full_model.save(full_model_path)

print("Complete MobileNetV2 model saved:", full_model_path)

# --------------------------------------------------
# 11. TRAINING GRAPHS
# --------------------------------------------------

pd.DataFrame(history.history).to_csv(
    EVALUATION_DIR / "mobilenet_training_history.csv",
    index=False
)

plt.figure(figsize=(10, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("MobileNetV2 - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(GRAPH_DIR / "mobilenet_accuracy.png", dpi=300)
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("MobileNetV2 - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(GRAPH_DIR / "mobilenet_loss.png", dpi=300)
plt.close()

print("Training graphs saved.")

# --------------------------------------------------
# 12. TEST EVALUATION
# --------------------------------------------------

print("\n========== MOBILENETV2 TEST EVALUATION ==========")

y_true = np.asarray(y_test)

# Warm-up full image-to-prediction model
for images, _ in datasets["test"].take(1):
    full_model(images, training=False)

inference_start = time.perf_counter()

probabilities = full_model.predict(
    datasets["test"],
    verbose=1
)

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

inference_ms_per_image = inference_time / len(y_true) * 1000

total_training_pipeline_time = (
    feature_extraction_time + head_training_time
)

print("\nMOBILENETV2 RESULTS")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall: {recall:.4f}")
print(f"Macro F1-score: {f1:.4f}")
print(
    f"Feature extraction time: "
    f"{feature_extraction_time / 60:.2f} minutes"
)
print(
    f"Classifier training time: "
    f"{head_training_time / 60:.2f} minutes"
)
print(
    f"Total training pipeline time: "
    f"{total_training_pipeline_time / 60:.2f} minutes"
)
print(f"Inference time: {inference_ms_per_image:.3f} ms/image")

# --------------------------------------------------
# 13. CLASSIFICATION REPORT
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

(EVALUATION_DIR / "mobilenet_classification_report.txt").write_text(
    report,
    encoding="utf-8"
)

# --------------------------------------------------
# 14. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(NUM_CLASSES)
)

plt.figure(figsize=(20, 17))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("MobileNetV2 - Confusion Matrix")
plt.colorbar()

positions = np.arange(NUM_CLASSES)
plt.xticks(positions, class_names, rotation=90, fontsize=6)
plt.yticks(positions, class_names, fontsize=6)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    CM_DIR / "mobilenet_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# --------------------------------------------------
# 15. SAVE METRICS
# --------------------------------------------------

metrics = {
    "model": "MobileNetV2 Transfer Learning",
    "number_of_classes": NUM_CLASSES,
    "training_images": int(len(y_train)),
    "test_images": int(len(y_true)),
    "accuracy": float(accuracy),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1_score": float(f1),
    "feature_extraction_time_seconds": float(feature_extraction_time),
    "classifier_training_time_seconds": float(head_training_time),
    "total_training_pipeline_time_seconds": float(total_training_pipeline_time),
    "inference_time_seconds": float(inference_time),
    "inference_ms_per_image": float(inference_ms_per_image),
    "epochs_completed": len(history.history["loss"])
}

with open(
    EVALUATION_DIR / "mobilenet_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

pd.DataFrame([metrics]).to_csv(
    EVALUATION_DIR / "mobilenet_metrics.csv",
    index=False
)

print("\n========== MOBILENETV2 COMPLETED ==========")
print("Model:", full_model_path)
print("Metrics:", EVALUATION_DIR / "mobilenet_metrics.json")
print("Report:", EVALUATION_DIR / "mobilenet_classification_report.txt")
print("Graphs:", GRAPH_DIR)
print("Confusion matrix:", CM_DIR)
print("Feature cache:", FEATURE_DIR)
