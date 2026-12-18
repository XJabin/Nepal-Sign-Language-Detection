# model.py — Train and convert Nepal Sign Language Detection model
import tensorflow as tf
import os
from datetime import datetime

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
img_size   = (224, 224)
batch_size = 32
epochs     = 10

log("📦 Loading training dataset...")
train_data = tf.keras.utils.image_dataset_from_directory(
    train_path,
    image_size=img_size,
    batch_size=batch_size,
    label_mode="categorical"
)

log("📦 Loading testing dataset...")
test_data = tf.keras.utils.image_dataset_from_directory(
    test_path,
    image_size=img_size,
    batch_size=batch_size,
    label_mode="categorical"
)

# Save class names to labels.txt
class_names = train_data.class_names
labels_path = os.path.join(model_dir, "labels.txt")
with open(labels_path, "w") as f:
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
