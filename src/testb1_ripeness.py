import argparse
import sys
import os
from pathlib import Path
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import tensorflow as tf

# --- Config ---
BASE_DIR = Path("C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn")
# <--- 1. MODIFIED: Point to the new B1 model in the B1_models folder
MODEL_PATH = BASE_DIR / "B1_models" / "ripeness_b1_best.keras"
# <--- 2. MODIFIED: Use the correct input size for B1
IMG_TARGET_SIZE = (240, 240)

# --- IMPORTANT: Must match the Keras alphabetical class order ---
CLASSES = ["overripe", "ripe", "unripe"]

# ----- Helper: Load and Preprocess Image -----
def load_and_preprocess(path, target_size):
    """
    Loads an image, converts to RGB, and resizes by SQUASHING
    to match the exact preprocessing from training.
    """
    try:
        img = Image.open(path).convert("RGB")
        # <--- 3. MODIFIED: Ensure resize uses the correct B1 target_size
        img = img.resize(target_size, Image.BILINEAR) 
        
        img_array = image.img_to_array(img)
        return img_array.astype("float32")
        
    except FileNotFoundError:
        print(f"❌ ERROR: Image file not found at '{path}'")
        return None
    except Exception as e:
        print(f"❌ ERROR: Could not load image '{path}': {e}")
        return None

def main(image_path):
    # --- 1. Load Model ---
    if not MODEL_PATH.exists():
        print(f"❌ ERROR: Model file not found at '{MODEL_PATH}'")
        print("   Have you run 'train_ripeness_b1.py' successfully?")
        sys.exit(1)
        
    print(f"🚀 Loading model from {MODEL_PATH}...")
    try:
        model = load_model(MODEL_PATH)
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ ERROR: Failed to load model: {e}")
        sys.exit(1)

    # --- 2. Load and Preprocess Image ---
    print(f"🔬 Loading test image: {image_path}")
    x = load_and_preprocess(image_path, IMG_TARGET_SIZE)
    if x is None:
        sys.exit(1) 

    x = np.expand_dims(x, axis=0) # Create a batch of 1

    # --- 3. Run Prediction (with Test-Time Augmentation) ---
    print("🧠 Running prediction (with TTA)...")
    
    pred1 = model.predict(x, verbose=0)[0]
    x_flip = tf.image.flip_left_right(x).numpy()
    pred2 = model.predict(x_flip, verbose=0)[0]
    pred = (pred1 + pred2) / 2.0

    # --- 4. Show Results ---
    idx = int(np.argmax(pred))
    conf = float(np.max(pred)) * 100

    print("\n--- 🌟 Prediction Results ---")
    print("   Probabilities:")
    for i, c in enumerate(CLASSES):
        print(f"      {c.title()}: {pred[i]*100:.2f}%")
        
    print(f"\n   🏆 Final Prediction: {CLASSES[idx].upper()} ({conf:.2f}%)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify durian ripeness from an image (B1 Model).")
    parser.add_argument(
        "image_path", 
        type=str, 
        help="The full path to the test image."
    )
    
    args = parser.parse_args()
    main(args.image_path)