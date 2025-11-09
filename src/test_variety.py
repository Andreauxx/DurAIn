from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image

# --- Config ---
MODEL_PATH = os.path.join("models", "variety_model.keras")
# --- IMPORTANT: Change this to your test image path ---
TEST_IMG_PATH = r"C:\Users\jeona\OneDrive\Documents\GitHub\DurAIn\data\tests\arancillo_test2.jpg" 
IMG_TARGET_SIZE = (224, 224)

# --- IMPORTANT: Must match the Keras class order from training ---
# (Yours was: ['Arancillo', 'D101', 'Puyat'])
CLASSES = ["Arancillo", "D101", "Puyat"]

# ----- HELPER: load and SQUASH to match training -----
def load_and_squash(path, target=(224, 224)):
    """
    Loads an image, converts to RGB, resizes by SQUASHING
    to *exactly* match the image_dataset_from_directory preprocessing.
    """
    img = Image.open(path).convert("RGB")
    img = img.resize(target, Image.BILINEAR) 
    # DO NOT divide by 255. The model's internal preprocess_input handles it.
    return image.img_to_array(img).astype("float32")

# --- 1. Load Model ---
print(f"Loading model from {MODEL_PATH}...")
model = load_model(MODEL_PATH)
print("✅ Model loaded.")

# --- 2. Load and Preprocess Image ---
print(f"Loading test image: {TEST_IMG_PATH}")
x = load_and_squash(TEST_IMG_PATH, IMG_TARGET_SIZE)
x = np.expand_dims(x, axis=0) # Create a batch of 1

# --- 3. (Optional) Test-Time Augmentation (TTA) ---
# 1. Prediction on the original image
pred1 = model.predict(x, verbose=0)[0]
# 2. Prediction on the horizontally flipped image
x_flip = x[:, :, ::-1, :] # Flip on the width axis
pred2 = model.predict(x_flip, verbose=0)[0]
# 3. Average the predictions
pred = (pred1 + pred2) / 2.0

# --- 4. Show Results ---
# The model's output is one-hot, but 'pred' is a probability array
# so the argmax logic is exactly the same as before.
idx = int(np.argmax(pred))
conf = float(np.max(pred)) * 100

print("\n--- Prediction Results (TTA Averaged) ---")
print("Probabilities:", {c: f"{p*100:.2f}%" for c, p in zip(CLASSES, pred)})
print(f"\nPredicted Variety: {CLASSES[idx]} ({conf:.2f}%)")