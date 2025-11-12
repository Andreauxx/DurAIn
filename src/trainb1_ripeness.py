import tensorflow as tf
# --- 1. IMPORT EFFICIENTNETB1 ---
from tensorflow.keras.applications import EfficientNetB1 
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os

# --- Paths & Constants ---
SPLIT_DATA_DIR = "C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn/data_split/ripeness_split"
TRAIN_DIR = os.path.join(SPLIT_DATA_DIR, "train")
VAL_DIR = os.path.join(SPLIT_DATA_DIR, "val")
TEST_DIR = os.path.join(SPLIT_DATA_DIR, "test")

# --- 2. UPDATE IMAGE SIZE FOR B1 ---
IMG_SIZE = (240, 240) 
BATCH = 32
EPOCHS = 50 
SEED = 42

# --- 3. UPDATE OUTPUT FILE PATHS ---
MODEL_DIR = "C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn/B1_models"
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "ripeness_b1_best.keras")
MODEL_FINAL_PATH = os.path.join(MODEL_DIR, "ripeness_b1_final.keras")
MODEL_LOG_PATH = os.path.join(MODEL_DIR, "ripeness_b1_log.csv")
REPORT_IMAGE_PATH = os.path.join(MODEL_DIR, "ripeness_b1_report.png")

# --- 1. Calculate Class Weights (Using your new train split numbers) ---
# (This section is unchanged, it is correct)
print("Calculating class weights from training set...")
class_names = ['overripe', 'ripe', 'unripe']
num_classes = len(class_names)
train_counts = {
    'overripe': 49,
    'ripe': 166,
    'unripe': 316
}
y_integers = []
for i, class_name in enumerate(class_names):
    count = train_counts[class_name]
    y_integers.extend([i] * count)
    print(f"Class: {class_name} (ID: {i}) -> {count} samples")
class_weight = compute_class_weight(
    'balanced',
    classes=np.unique(y_integers),
    y=np.array(y_integers)
)
class_weight_dict = dict(enumerate(class_weight))
print("Class Weights:", class_weight_dict)
print("-" * 30)

# --- 2. Load Dataset (Using new split folders) ---
# (This section is unchanged, it correctly uses the new IMG_SIZE)
train_ds = image_dataset_from_directory(
    TRAIN_DIR,
    label_mode='int', 
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH
)
val_ds = image_dataset_from_directory(
    VAL_DIR,
    label_mode='int', 
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH
)
print("Classes (from Keras):", train_ds.class_names)
print("-" * 30)

# --- 3. Optimize pipeline & One-Hot Encoding ---
# (This section is unchanged)
def to_one_hot(image, label):
    label = tf.one_hot(label, num_classes)
    return image, label
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(to_one_hot, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds = val_ds.map(to_one_hot, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

# --- 4. Data Augmentation ---
# (This section is unchanged)
data_augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.3),
    layers.RandomZoom(0.3),
    layers.RandomBrightness(0.2),
    layers.RandomContrast(0.2),
], name="data_augmentation")


# --- 5. Build Model (EfficientNetB1) ---
# --- 4. UPDATE BASE MODEL ---
base_model = EfficientNetB1(include_top=False, input_shape=IMG_SIZE + (3,), weights="imagenet")
base_model.trainable = False

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = data_augment(inputs)
x = tf.keras.applications.efficientnet.preprocess_input(x) # This preprocess function works for B0-B7
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x) 
model = models.Model(inputs, outputs)

# --- 6. Define Callbacks ---
# (This section is unchanged, it correctly uses the new MODEL_SAVE_PATH)
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6)
checkpoint = ModelCheckpoint(MODEL_SAVE_PATH, monitor="val_loss", save_best_only=True, mode="min")
csv_logger = CSVLogger(MODEL_LOG_PATH)
callbacks_list = [early_stop, reduce_lr, checkpoint, csv_logger]

# --- 7. Compile (Initial Training) ---
# (This section is unchanged)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"]
)
model.summary()

# --- 8. Train (Feature Extraction Phase) ---
# (This section is unchanged)
print("\n--- 1. Starting Initial Training (Feature Extraction) ---")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weight_dict,
    callbacks=callbacks_list
)

# --- 9. Fine-Tuning ---
# (This section is unchanged, logic will apply to B1)
if history.epoch:
    last_epoch = history.epoch[-1] + 1
    print("\n--- 2. Starting Fine-Tuning ---")
    base_model.trainable = True
    
    # Fine-tune the top layers
    for layer in base_model.layers[:-40]: # This heuristic is fine for B1 too
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5), 
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"]
    )
    FINE_TUNE_EPOCHS = 50 
    total_epochs = last_epoch + FINE_TUNE_EPOCHS

    history_ft = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=total_epochs,
        initial_epoch=last_epoch,
        callbacks=callbacks_list,
        class_weight=class_weight_dict
    )
    
    acc = history.history['accuracy'] + history_ft.history['accuracy']
    val_acc = history.history['val_accuracy'] + history_ft.history['val_accuracy']
    loss = history.history['loss'] + history_ft.history['loss']
    val_loss = history.history['val_loss'] + history_ft.history['val_loss']

else: 
    print("Training stopped early. No fine-tuning performed.")
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

# --- 10. Save Final Model ---
# (This section is unchanged, it correctly uses the new MODEL_FINAL_PATH)
model.save(MODEL_FINAL_PATH)
print(f"✅ Best model saved to {MODEL_SAVE_PATH}")
print(f"✅ Final model saved to {MODEL_FINAL_PATH}")
print(f"📈 Training logs saved to {MODEL_LOG_PATH}")

# --- 11. Plot Accuracy & Loss ---
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(acc, label='train_acc')
plt.plot(val_acc, label='val_acc')
if 'history_ft' in locals(): 
    plt.axvline(last_epoch - 1, color='gray', linestyle='--', label='Start Fine-Tuning')
# --- 5. UPDATE PLOT TITLES ---
plt.title('Ripeness Classification Accuracy (EfficientNetB1)')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(loss, label='train_loss')
plt.plot(val_loss, label='val_loss')
if 'history_ft' in locals():
    plt.axvline(last_epoch - 1, color='gray', linestyle='--', label='Start Fine-Tuning')
plt.title('Ripeness Classification Loss (EfficientNetB1)')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig(REPORT_IMAGE_PATH)
print(f"📈 Plots saved to {REPORT_IMAGE_PATH}")
# plt.show() 

# --- 12. FINAL EVALUATION (The "Papaya Paper" Method) ---
# (This section is unchanged, it correctly uses the new test/model paths)
print("\n--- 3. Starting Final Evaluation on TEST Set ---")
best_model = tf.keras.models.load_model(MODEL_SAVE_PATH)

test_ds = image_dataset_from_directory(
    TEST_DIR,
    label_mode='int', 
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH,
    shuffle=False 
)

y_true = np.concatenate([y for x, y in test_ds], axis=0)
test_ds_prefetched = test_ds.map(to_one_hot, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
y_pred_probs = best_model.predict(test_ds_prefetched)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\n--- 📊 Classification Report (Test Set) ---")
print(classification_report(y_true, y_pred, target_names=class_names))

print("\n--- 🧮 Confusion Matrix (Test Set) ---")
cm = confusion_matrix(y_true, y_pred)
print(cm)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names)
# --- 6. UPDATE PLOT TITLES ---
plt.title('Ripeness B1 - Confusion Matrix (Test Set)')
plt.ylabel('Actual Class')
plt.xlabel('Predicted Class')
plt.tight_layout()
cm_path = os.path.join(MODEL_DIR, "ripeness_b1_confusion_matrix.png") # <-- 6. UPDATE FILENAME
plt.savefig(cm_path)
print(f"\n✅ Confusion Matrix saved to {cm_path}")
print("--- 🎉 Training and Evaluation Complete ---")