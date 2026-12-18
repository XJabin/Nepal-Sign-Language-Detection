# model.py - Train and convert Nepal Sign Language Detection model
import json
import os
import random
from datetime import datetime, timezone

import numpy as np
import tensorflow as tf

# Log helper
def log(message):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")

# Paths (relative to project root)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(BASE_DIR, "asl_alphabet_train")
test_path  = os.path.join(BASE_DIR, "asl_alphabet_test")
model_dir  = os.path.join(BASE_DIR, "model")
os.makedirs(model_dir, exist_ok=True)

if not os.path.isdir(train_path):
    raise FileNotFoundError(
        f"Training dataset directory not found: {train_path}"
    )
if not os.path.isdir(test_path):
    raise FileNotFoundError(
        f"Testing dataset directory not found: {test_path}"
    )

# Hyperparameters
img_size = (224, 224)
batch_size = 32
epochs = 10
seed = 42
expected_class_names = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z", "del", "nothing", "space",
]

random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)

log("📦 Loading training dataset...")
train_data = tf.keras.utils.image_dataset_from_directory(
    train_path,
    image_size=img_size,
    batch_size=batch_size,
    label_mode="categorical",
    shuffle=True,
    seed=seed,
)

log("📦 Loading testing dataset...")
test_data = tf.keras.utils.image_dataset_from_directory(
    test_path,
    image_size=img_size,
    batch_size=batch_size,
    label_mode="categorical",
    shuffle=False,
)

# Save class names to labels.txt
class_names = train_data.class_names
test_class_names = test_data.class_names
if class_names != test_class_names:
    raise RuntimeError(
        "Training and held-out test class sets differ.\n"
        f"Training classes: {class_names}\n"
        f"Held-out classes: {test_class_names}"
    )
if class_names != expected_class_names:
    raise RuntimeError(
        f"Expected exactly 29 ASL classes, but found {len(class_names)}: "
        f"{class_names}. Reorganize the dataset as one subdirectory per class "
        "rather than placing the dataset root as a class."
    )

labels_path = os.path.join(model_dir, "labels.txt")
with open(labels_path, "w", encoding="utf-8") as f:
    for label in class_names:
        f.write(label + "\n")
log(f"✅ Classes saved ({len(class_names)}): {class_names}")

# Normalize input
normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)
train_data = train_data.map(lambda x, y: (normalization_layer(x), y)).prefetch(tf.data.AUTOTUNE)
test_data  = test_data.map(lambda x, y: (normalization_layer(x), y)).prefetch(tf.data.AUTOTUNE)

# Build model using MobileNetV2 transfer learning
def create_model(num_classes):
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
    from tensorflow.keras.models import Model

    base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    # Freeze all except last 20 layers
    for layer in base_model.layers[:-20]:
        layer.trainable = False

    x = GlobalAveragePooling2D()(base_model.output)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    x = Dense(64, activation="relu")(x)
    output = Dense(num_classes, activation="softmax")(x)
    model = Model(inputs=base_model.input, outputs=output)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model

log("🚀 Building and training model...")
model = create_model(len(class_names))

# TensorBoard callback
tb_callback = tf.keras.callbacks.TensorBoard(log_dir=os.path.join(BASE_DIR, "logs"), histogram_freq=1)
es_callback = tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)

model.fit(
    train_data,
    validation_data=test_data,
    epochs=epochs,
    callbacks=[tb_callback, es_callback]
)

# Evaluate on the held-out test dataset and save reproducible metrics.
test_loss, test_accuracy = model.evaluate(test_data, verbose=0)

true_labels = []
predicted_labels = []
for images, labels in test_data:
    probabilities = model.predict(images, verbose=0)
    true_labels.extend(np.argmax(labels.numpy(), axis=1).tolist())
    predicted_labels.extend(np.argmax(probabilities, axis=1).tolist())

num_classes = len(class_names)
confusion = np.zeros((num_classes, num_classes), dtype=int)
for true_label, predicted_label in zip(true_labels, predicted_labels):
    confusion[true_label, predicted_label] += 1

per_class = {}
for index, label in enumerate(class_names):
    true_positive = int(confusion[index, index])
    false_positive = int(confusion[:, index].sum() - true_positive)
    false_negative = int(confusion[index, :].sum() - true_positive)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    support = int(confusion[index, :].sum())
    per_class[label] = {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "support": support,
    }

results = {
    "evaluated_at": datetime.now(timezone.utc).isoformat(),
    "dataset": {
        "training": train_path,
        "held_out_test": test_path,
        "class_count": num_classes,
        "class_names": class_names,
        "held_out_sample_count": len(true_labels),
    },
    "training": {
        "seed": seed,
        "image_size": list(img_size),
        "batch_size": batch_size,
        "epochs_requested": epochs,
    },
    "held_out_test": {
        "loss": round(float(test_loss), 6),
        "accuracy": round(float(test_accuracy), 6),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    },
}

results_path = os.path.join(model_dir, "test_results.json")
with open(results_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
log(f"✅ Held-out test results saved → {results_path}")

results_dir = os.path.join(BASE_DIR, "results")
os.makedirs(results_dir, exist_ok=True)

public_results_path = os.path.join(results_dir, "results.json")
with open(public_results_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

confusion_path = os.path.join(results_dir, "confusion_matrix.json")
with open(confusion_path, "w", encoding="utf-8") as f:
    json.dump(
        {
            "class_names": class_names,
            "confusion_matrix": confusion.tolist(),
        },
        f,
        indent=2,
    )
log(f"✅ Public test results saved → {public_results_path}")

# Save Keras model
h5_path = os.path.join(model_dir, "sign_language_model.h5")
model.save(h5_path)
log(f"✅ Keras model saved → {h5_path}")

# Convert to TFLite
log("🔄 Converting to TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
tflite_path = os.path.join(model_dir, "sign_language_model.tflite")
with open(tflite_path, "wb") as f:
    f.write(tflite_model)
log(f"✅ TFLite model saved → {tflite_path}")
log("🎉 Training complete!")
