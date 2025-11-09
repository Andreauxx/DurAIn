import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
# <--- NEW: Using EfficientNetB1
from tensorflow.keras.applications import EfficientNetB1
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import numpy as np
import os

# --- Paths & constants ---
DATA_DIR = os.path.join("data", "variety")
IMG_SIZE = (240, 240) # <--- NEW: B1 uses a 240x240 input size
BATCH = 32
EPOCHS = 50
SEED = 42
MODEL_SAVE_PATH = os.path.join("models", "variety_model_b1.keras") # <--- NEW: New model name
MODEL_LOG_PATH = os.path.join("models", "variety_model_b1_log.csv") # <--- NEW: New log name

# --- 1️⃣ Compute class weights ---
print("Calculating class weights...")
class_names = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
print("Classes found:", class_names)
num_classes = len(class_names) 

y_integers = []
for i, class_name in enumerate(class_names):
    class_dir = os.path.join(DATA_DIR, class_name)
    count = len([f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
    y_integers.extend([i] * count)

class_weight = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_integers),
    y=np.array(y_integers)
)
class_weight_dict = dict(enumerate(class_weight))
print("Class weights:", class_weight_dict)
print("-" * 30)

# --- 2️⃣ Load dataset ---
train_ds = image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE, # Using 240x240
    batch_size=BATCH
)
val_ds = image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE, # Using 240x240
    batch_size=BATCH
)
print("Keras class order:", train_ds.class_names)
print("-" * 30)

# Convert labels to one-hot for label_smoothing
def to_one_hot(image, label):
    label = tf.one_hot(label, num_classes)
    return image, label

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(to_one_hot, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds = val_ds.map(to_one_hot, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

# --- 3️⃣ Data augmentation ---
data_augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),      
    layers.RandomZoom(0.2),        
    layers.RandomBrightness(0.2),
    layers.RandomContrast(0.2),    
    layers.RandomSaturation(0.2)   
], name="data_augmentation")

# --- 4️⃣ Build model ---
# <--- NEW: Using EfficientNetB1 and its preprocess_input
base_model = EfficientNetB1(include_top=False, input_shape=IMG_SIZE + (3,), weights="imagenet")
base_model.trainable = False

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = data_augment(inputs)
x = tf.keras.applications.efficientnet.preprocess_input(x) # This preprocess works for B0-B7
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.5)(x) 
outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = models.Model(inputs, outputs)

# --- 5️⃣ Callbacks ---
early_stop = EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6)
checkpoint = ModelCheckpoint(MODEL_SAVE_PATH, monitor="val_accuracy", save_best_only=True, mode="max", verbose=1)
csv_logger = CSVLogger(MODEL_LOG_PATH) 

callbacks_list = [early_stop, reduce_lr, checkpoint, csv_logger] 

# --- 6️⃣ Compile (Initial) ---
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1), 
    metrics=["accuracy"]
)
model.summary() # Note: This will show more parameters than B0

# --- 7️⃣ Train (feature extraction) ---
print("\n--- Starting feature extraction ---")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weight_dict,
    callbacks=callbacks_list
)

# --- 8️⃣ Fine-tune ---
print("\n--- Fine-tuning EfficientNetB1 ---")
base_model.trainable = True
# <--- NEW: Unfreeze more layers (top 40)
for layer in base_model.layers[:-40]: 
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), 
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
              metrics=["accuracy"])

FINE_TUNE_EPOCHS = 20 
last_epoch = len(history.history['accuracy'])
total_epochs = last_epoch + FINE_TUNE_EPOCHS 

print(f"Continuing training from epoch {last_epoch} to {total_epochs}...")

history_ft = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=total_epochs,
    initial_epoch=last_epoch,
    callbacks=callbacks_list,
    class_weight=class_weight_dict
)

# --- 9️⃣ Plot performance ---
acc = history.history['accuracy'] + history_ft.history['accuracy']
val_acc = history.history['val_accuracy'] + history_ft.history['val_accuracy']
loss = history.history['loss'] + history_ft.history['loss']
val_loss = history.history['val_loss'] + history_ft.history['val_loss']

plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)
plt.plot(acc, label='Train Accuracy')
plt.plot(val_acc, label='Validation Accuracy')
plt.axvline(last_epoch, color='gray', linestyle='--', label='Start Fine-Tuning')
plt.title('Variety Classification Accuracy (EfficientNetB1)')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(loss, label='Train Loss')
plt.plot(val_loss, label='Validation Loss')
plt.axvline(last_epoch, color='gray', linestyle='--', label='Start Fine-Tuning')
plt.title('Variety Classification Loss (EfficientNetB1)')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()
print(f"✅ Training complete. Best model saved to {MODEL_SAVE_PATH}")
print(f"📈 Training logs saved to {MODEL_LOG_PATH}")