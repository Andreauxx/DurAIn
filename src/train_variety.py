import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image

# --- Paths & constants ---
# --- Paths & constants ---
DATA_DIR = os.path.join("data", "variety")
BACKGROUNDS_DIR = os.path.join("data", "backgrounds")
IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS = 50
SEED = 42  # <-- ADD THIS LINE BACK

MODEL_SAVE_PATH = os.path.join("models", "variety_model_b0_virtual_bg.keras") 
MODEL_LOG_PATH = os.path.join("models", "variety_model_b0_virtual_bg_log.csv")

# --- Load Background Images ---
print(f"Loading background images from {BACKGROUNDS_DIR}...")
background_files = [os.path.join(BACKGROUNDS_DIR, f) for f in os.listdir(BACKGROUNDS_DIR) 
                    if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

if not background_files:
    raise ValueError(f"No background images found in {BACKGROUNDS_DIR}. Please add some diverse images.")

# Load backgrounds into memory as TensorFlow tensors, resized to IMG_SIZE
background_images = []
for bg_file in background_files:
    img = tf.io.read_file(bg_file)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) # Ensure float32 for consistency
    background_images.append(img)
print(f"Loaded {len(background_images)} background images.")
# Create a repeating, shuffled dataset of backgrounds
background_dataset = tf.data.Dataset.from_tensor_slices(background_images).cache().shuffle(len(background_images)).repeat()


# --- Custom Function: Apply Virtual Background ---
@tf.function
def apply_virtual_background(image_tensor, background_tensor):
    """
    Replaces a predominantly white background in image_tensor with background_tensor.
    """
    image_tensor_float = tf.cast(image_tensor, tf.float32) # Ensure image is float
    
    # Create a mask for white pixels (or near-white)
    white_threshold = 250.0 
    
    # Create a mask where white pixels are True (1.0), others are False (0.0)
    mask = tf.reduce_all(image_tensor_float >= white_threshold, axis=-1, keepdims=True)
    mask = tf.cast(mask, tf.float32)

    # Use the mask to blend:
    # If mask is 1 (white pixel), use background.
    # If mask is 0 (durian pixel), use original image.
    new_image = (background_tensor * mask) + (image_tensor_float * (1.0 - mask))
    
    return tf.cast(tf.clip_by_value(new_image, 0, 255), tf.float32)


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
# Load the raw images (as (image, label) tuples)
train_raw_ds = image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH,
    interpolation="bilinear"
)
val_raw_ds = image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH,
    interpolation="bilinear"
)
print("Keras class order:", train_raw_ds.class_names)
print("-" * 30)


# --- FIXED DATA PIPELINE ---
AUTOTUNE = tf.data.AUTOTUNE

# THIS IS THE FIXED FUNCTION
# It takes the (image, label) tuple and one background image
def preprocess_image_and_add_background(image_label_tuple, background_image):
    # 1. Unpack the image/label tuple
    image, label = image_label_tuple
    
    # 2. Apply virtual background
    image_with_bg = apply_virtual_background(image, background_image)

    # 3. Convert label to one-hot
    label_one_hot = tf.one_hot(label, num_classes)
    return image_with_bg, label_one_hot

# THIS IS THE FIXED PIPELINE
# 1. Unbatch the raw datasets to process images individually
train_raw_ds_unbatched = train_raw_ds.unbatch()
val_raw_ds_unbatched = val_raw_ds.unbatch()

# 2. Zip the (image, label) stream with the (background) stream
train_combined_ds = tf.data.Dataset.zip((train_raw_ds_unbatched, background_dataset))
val_combined_ds = tf.data.Dataset.zip((val_raw_ds_unbatched, background_dataset))

# 3. Map the processing function
train_ds = train_combined_ds.map(preprocess_image_and_add_background, num_parallel_calls=AUTOTUNE)
val_ds = val_combined_ds.map(preprocess_image_and_add_background, num_parallel_calls=AUTOTUNE)

# 4. Re-batch and prefetch the final datasets
train_ds = train_ds.batch(BATCH).prefetch(AUTOTUNE)
val_ds = val_ds.batch(BATCH).prefetch(AUTOTUNE)
# --- END OF FIX ---



# --- 3️⃣ Data augmentation (Final compatible version) ---
data_augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.4),
    layers.RandomZoom(0.3),
    layers.RandomBrightness(0.2),
    layers.RandomContrast(0.2),
    # ✅ Oldest-compatible RandomErasing syntax
    tf.keras.layers.RandomErasing(0.5, (0.02, 0.25))
], name="data_augmentation")

# --- 4️⃣ Build model ---
base_model = EfficientNetB0(include_top=False, input_shape=IMG_SIZE + (3,), weights="imagenet")
base_model.trainable = False

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = data_augment(inputs)
x = tf.keras.applications.efficientnet.preprocess_input(x) # EfficientNet's specific preprocessing
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x) 
outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = models.Model(inputs, outputs)

# --- 5️⃣ Callbacks ---
early_stop = EarlyStopping(monitor="val_accuracy", patience=7, restore_best_weights=True) # Increased patience
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-6) # Increased patience
checkpoint = ModelCheckpoint(MODEL_SAVE_PATH, monitor="val_accuracy", save_best_only=True, mode="max", verbose=1)
csv_logger = CSVLogger(MODEL_LOG_PATH) 

callbacks_list = [early_stop, reduce_lr, checkpoint, csv_logger] 

# --- 6️⃣ Compile (Initial) ---
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1), 
    metrics=["accuracy"]
)
model.summary() 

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
print("\n--- Fine-tuning EfficientNetB0 ---")
base_model.trainable = True
# Unfreeze the last 50 layers
for layer in base_model.layers[:-50]: 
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
plt.title('Variety Classification Accuracy (EfficientNetB0)')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(loss, label='Train Loss')
plt.plot(val_loss, label='Validation Loss')
plt.axvline(last_epoch, color='gray', linestyle='--', label='Start Fine-Tuning')
plt.title('Variety Classification Loss (EfficientNetB0)')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()
print(f"✅ Training complete. Best model saved to {MODEL_SAVE_PATH}")
print(f"📈 Training logs saved to {MODEL_LOG_PATH}")