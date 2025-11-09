import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import numpy as np
import os

# --- Paths & constants ---
DATA_DIR = os.path.join("data", "variety")
IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS = 50
SEED = 42
MODEL_SAVE_PATH = os.path.join("models", "variety_model.keras")

# --- 1️⃣ Compute class weights ---
print("Calculating class weights...")
class_names = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
print("Classes found:", class_names)
num_classes = len(class_names) # <-- Get number of classes here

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

# --- 2️⃣ Load dataset ---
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
print("Keras class order:", train_ds.class_names)

# --- START OF FIX: Convert labels to one-hot ---
# We must do this to use label_smoothing
def to_one_hot(image, label):
    label = tf.one_hot(label, num_classes)
    return image, label

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(to_one_hot, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds = val_ds.map(to_one_hot, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
# --- END OF FIX ---


# --- 3️⃣ Data augmentation ---
data_augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.15),
    layers.RandomBrightness(0.2)
])

# --- 4️⃣ Build model ---
base_model = EfficientNetB0(include_top=False, input_shape=IMG_SIZE + (3,), weights="imagenet")
base_model.trainable = False

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = data_augment(inputs)
x = tf.keras.applications.efficientnet.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = models.Model(inputs, outputs)

# --- 5️⃣ Callbacks ---
early_stop = EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6)
checkpoint = ModelCheckpoint(MODEL_SAVE_PATH, monitor="val_accuracy", save_best_only=True, mode="max", verbose=1)

callbacks_list = [early_stop, reduce_lr, checkpoint]

# --- 6️⃣ Compile ---
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    # --- MODIFIED: Use the correct loss function ---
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
print("\n--- Fine-tuning EfficientNet ---")
base_model.trainable = True
for layer in base_model.layers[:-25]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              # --- MODIFIED: Use the correct loss function ---
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
              metrics=["accuracy"])

# How many more epochs to train for (let's give it more room)
FINE_TUNE_EPOCHS = 20 

# Get the number of epochs the first phase *actually* ran
last_epoch = len(history.history['accuracy'])

# Set the total number of epochs to run *until*
total_epochs = last_epoch + FINE_TUNE_EPOCHS 

print(f"Continuing training from epoch {last_epoch} to {total_epochs}...")

history_ft = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=total_epochs,           # Train *until* this epoch number
    initial_epoch=last_epoch,      # Start *from* this epoch number
    callbacks=callbacks_list,
    class_weight=class_weight_dict
)

# --- 9️⃣ Plot performance ---
acc = history.history['accuracy'] + history_ft.history['accuracy']
val_acc = history.history['val_accuracy'] + history_ft.history['val_accuracy']
loss = history.history['loss'] + history_ft.history['loss']
val_loss = history.history['val_loss'] + history_ft.history['val_loss']

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(acc, label='train_acc')
plt.plot(val_acc, label='val_acc')
plt.axvline(len(history.history['accuracy']), color='gray', linestyle='--', label='Start Fine-Tuning')
plt.title('Variety Classification Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(loss, label='train_loss')
plt.plot(val_loss, label='val_loss')
plt.axvline(len(history.history['accuracy']), color='gray', linestyle='--', label='Start Fine-Tuning')
plt.title('Variety Classification Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()