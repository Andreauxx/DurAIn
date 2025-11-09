import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import os
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

# --- Paths & Constants ---
DATA_DIR = os.path.join("data", "ripeness")
IMG_SIZE = (224, 224)
BATCH = 32
# Set a high number of epochs; EarlyStopping will find the true best number
EPOCHS = 50 
SEED = 42
# Save model to the path your test script expects
MODEL_SAVE_PATH = os.path.join("models", "ripeness_model_balanced.keras") 

# --- 1. NEW: Calculate Class Weights (Fix for Imbalance) ---
print("Calculating class weights...")
# Get class names in the correct order (alphabetical)
class_names = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
print("Classes found:", class_names)

class_counts = {}
total_samples = 0
y_integers = [] # A list to hold the integer label for every single sample

for i, class_name in enumerate(class_names):
    class_dir = os.path.join(DATA_DIR, class_name)
    # Ensure we only count image files
    count = len([f for f in os.listdir(class_dir) if os.path.isfile(os.path.join(class_dir, f))])
    class_counts[class_name] = count
    total_samples += count
    y_integers.extend([i] * count) # Add 'count' number of labels 'i'

print("Class Counts:", class_counts)

# Calculate weights
class_weight = compute_class_weight(
    'balanced',
    classes=np.unique(y_integers),
    y=np.array(y_integers)
)
# Convert to a dictionary format that model.fit() understands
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

# Verify class names from Keras (should match manual calculation)
print("Classes (from Keras):", train_ds.class_names)

# --- 3. Optimize pipeline ---
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# --- 4. Data Augmentation ---
data_augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomBrightness(0.15)
])

# --- 5. Build Model (EfficientNetB0) ---
base_model = EfficientNetB0(include_top=False, input_shape=IMG_SIZE+(3,), weights="imagenet")
base_model.trainable = False # Freeze base model for initial training

inputs = layers.Input(shape=IMG_SIZE+(3,))
x = data_augment(inputs)
x = tf.keras.applications.efficientnet.preprocess_input(x) # Preprocessing is part of the model
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = models.Model(inputs, outputs)

# --- 6. NEW: Define Callbacks (For Smarter Training) ---
early_stop = EarlyStopping(
    monitor='val_accuracy',  # Monitor validation accuracy
    patience=5,              # Stop after 5 epochs of no improvement
    restore_best_weights=True # Keep the best model weights
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss', # Monitor validation loss
    factor=0.2,         # Reduce LR by a factor of 5
    patience=2,         # Reduce after 2 epochs of no improvement
    min_lr=1e-6         # Don't go lower than this
)
callbacks_list = [early_stop, reduce_lr]

# --- 7. Compile (Initial) ---
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# --- 8. Train (Initial) ---
print("\n--- 1. Starting Initial Training (Feature Extraction) ---")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,                 # Set high, callbacks will stop it
    class_weight=class_weight_dict,# <-- ADDED: Use class weights
    callbacks=callbacks_list       # <-- ADDED: Use callbacks
)

# --- 9. Fine-tune ---
print("\n--- 2. Starting Fine-Tuning ---")
base_model.trainable = True # Unfreeze the base model

# We MUST re-compile the model for changes to take effect
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5), # Use a very low learning rate
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# How many more epochs to train for
FINE_TUNE_EPOCHS = 10 
total_epochs = history.epoch[-1] + FINE_TUNE_EPOCHS # Total epochs to run until

# Continue training
history_ft = model.fit(
    train_ds, 
    validation_data=val_ds, 
    epochs=total_epochs,           # Train *until* this epoch number
    initial_epoch=history.epoch[-1], # Start *from* the last epoch
    callbacks=callbacks_list       # Re-use the same smart callbacks
)

# --- 10. Save Model ---
os.makedirs("models", exist_ok=True)
model.save(MODEL_SAVE_PATH)
print(f"✅ Model saved as {MODEL_SAVE_PATH}")

# --- 11. Plot Combined Accuracy & Loss ---
# Combine history from initial training and fine-tuning
acc = history.history['accuracy'] + history_ft.history['accuracy']
val_acc = history.history['val_accuracy'] + history_ft.history['val_accuracy']
loss = history.history['loss'] + history_ft.history['loss']
val_loss = history.history['val_loss'] + history_ft.history['val_loss']

# Plot Accuracy
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(acc, label='train_acc')
plt.plot(val_acc, label='val_acc')
plt.axvline(history.epoch[-1], color='gray', linestyle='--', label='Start Fine-Tuning')
plt.title('Ripeness Classification Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(loss, label='train_loss')
plt.plot(val_loss, label='val_loss')
plt.axvline(history.epoch[-1], color='gray', linestyle='--', label='Start Fine-Tuning')
plt.title('Ripeness Classification Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()