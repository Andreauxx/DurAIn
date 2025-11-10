import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import numpy as np
import os

# --- Paths & Constants ---
DATA_DIR = os.path.join("data", "ripeness")
IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS = 50
SEED = 42
MODEL_SAVE_PATH = os.path.join("models", "ripeness_model_balanced.keras")
MODEL_LOG_PATH = os.path.join("models", "ripeness_model_balanced_log.csv")

# --- 1. Calculate Class Weights ---
print("Calculating class weights...")
class_names = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
print("Classes found:", class_names)
num_classes = len(class_names)

class_counts = {}
total_samples = 0
y_integers = []

for i, class_name in enumerate(class_names):
    class_dir = os.path.join(DATA_DIR, class_name)
    count = len([f for f in os.listdir(class_dir) if os.path.isfile(os.path.join(class_dir, f))])
    class_counts[class_name] = count
    total_samples += count
    y_integers.extend([i] * count)

print("Class Counts:", class_counts)

class_weight = compute_class_weight(
    'balanced',
    classes=np.unique(y_integers),
    y=np.array(y_integers)
)
class_weight_dict = dict(enumerate(class_weight))

print(f"Total Samples: {total_samples}")
print("Class Weights:", class_weight_dict)
print("-" * 30)

# --- 2. Load Dataset ---
train_ds = image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH
)
val_ds = image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH
)

print("Classes (from Keras):", train_ds.class_names)
print("-" * 30)

# --- 3. Optimize pipeline & One-Hot Encoding ---
def to_one_hot(image, label):
    label = tf.one_hot(label, num_classes)
    return image, label

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(to_one_hot, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds = val_ds.map(to_one_hot, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

# --- 4. Data Augmentation (Compatible Version) ---
data_augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.3),
    layers.RandomZoom(0.3),
    layers.RandomBrightness(0.2),
    layers.RandomContrast(0.2),
    # ✅ Compatible RandomErasing call
    tf.keras.layers.RandomErasing(0.5, (0.02, 0.33))
], name="data_augmentation")

# --- 5. Build Model (EfficientNetB0) ---
base_model = EfficientNetB0(include_top=False, input_shape=IMG_SIZE + (3,), weights="imagenet")
base_model.trainable = False

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = data_augment(inputs)
x = tf.keras.applications.efficientnet.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)
model = models.Model(inputs, outputs)

# --- 6. Define Callbacks ---
early_stop = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=1e-6)
checkpoint = ModelCheckpoint(MODEL_SAVE_PATH, monitor="val_accuracy", save_best_only=True, mode="max")
csv_logger = CSVLogger(MODEL_LOG_PATH)
callbacks_list = [early_stop, reduce_lr, checkpoint, csv_logger]

# --- 7. Compile (Initial Training) ---
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"]
)
model.summary()

# --- 8. Train (Feature Extraction Phase) ---
print("\n--- 1. Starting Initial Training (Feature Extraction) ---")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weight_dict,
    callbacks=callbacks_list
)

# --- 9. Fine-Tuning ---
print("\n--- 2. Starting Fine-Tuning ---")
base_model.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"]
)

FINE_TUNE_EPOCHS = 20
last_epoch = len(history.history['accuracy'])
total_epochs = last_epoch + FINE_TUNE_EPOCHS

history_ft = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=total_epochs,
    initial_epoch=last_epoch,
    callbacks=callbacks_list,
    class_weight=class_weight_dict
)

# --- 10. Save Model ---
model.save(MODEL_SAVE_PATH.replace(".keras", "_final.keras"))
print(f"✅ Best model saved to {MODEL_SAVE_PATH}")
print(f"📈 Training logs saved to {MODEL_LOG_PATH}")

# --- 11. Plot Accuracy & Loss ---
acc = history.history['accuracy'] + history_ft.history['accuracy']
val_acc = history.history['val_accuracy'] + history_ft.history['val_accuracy']
loss = history.history['loss'] + history_ft.history['loss']
val_loss = history.history['val_loss'] + history_ft.history['val_loss']

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(acc, label='train_acc')
plt.plot(val_acc, label='val_acc')
plt.axvline(last_epoch, color='gray', linestyle='--', label='Start Fine-Tuning')
plt.title('Ripeness Classification Accuracy (EfficientNetB0)')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(loss, label='train_loss')
plt.plot(val_loss, label='val_loss')
plt.axvline(last_epoch, color='gray', linestyle='--', label='Start Fine-Tuning')
plt.title('Ripeness Classification Loss (EfficientNetB0)')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()
