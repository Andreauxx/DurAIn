import argparse
import sys
import os
from pathlib import Path
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# --- Config ---
# Use pathlib for modern, clean path handling
BASE_DIR = Path(__file__).resolve().parent.parent
# <--- MODIFIED: Point to the new B1 model
MODEL_PATH = BASE_DIR / "models" / "variety_model_b0_virtual_bg.keras"# <--- MODIFIED: Use the B1 input size
IMG_TARGET_SIZE = (224, 224)
# --- IMPORTANT: Must match the Keras class order from training ---
# (Yours was: ['Arancillo', 'D101', 'Puyat'])
CLASSES = ["Arancillo", "D101", "Puyat"]

# ----- HELPER: load and SQUASH to match training -----
def load_and_squash(path, target=(240, 240)): # <--- Default size updated
    """
    Loads an image, converts to RGB, resizes by SQUASHING
    to *exactly* match the image_dataset_from_directory preprocessing.
    """
    try:
        img = Image.open(path).convert("RGB")
        img = img.resize(target, Image.BILINEAR)
        # DO NOT divide by 255. The model's internal preprocess_input handles it.
        return image.img_to_array(img).astype("float32")
    except FileNotFoundError:
        print(f"Error: Image file not found at '{path}'")
        return None
    except Exception as e:
        print(f"Error loading image '{path}': {e}")
        return None

def main(image_path):
    # --- 1. Load Model ---
    if not MODEL_PATH.exists():
        print(f"Error: Model file not found at '{MODEL_PATH}'")
        sys.exit(1)
        
    print(f"Loading model from {MODEL_PATH}...")
    try:
        model = load_model(MODEL_PATH)
        print("✅ Model loaded.")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    # --- 2. Load and Preprocess Image ---
    print(f"Loading test image: {image_path}")
    x = load_and_squash(image_path, IMG_TARGET_SIZE)
    if x is None:
        sys.exit(1) # Exit if image loading failed

    x = np.expand_dims(x, axis=0) # Create a batch of 1

    # --- 3. Test-Time Augmentation (TTA) ---
    print("Running predictions (TTA)...")
    # 1. Prediction on the original image
    pred1 = model.predict(x, verbose=0)[0]
    # 2. Prediction on the horizontally flipped image
    x_flip = x[:, :, ::-1, :] # Flip on the width axis
    pred2 = model.predict(x_flip, verbose=0)[0]
    # 3. Average the predictions
    pred = (pred1 + pred2) / 2.0

    # --- 4. Show Results ---
    idx = int(np.argmax(pred))
    conf = float(np.max(pred)) * 100

    print("\n--- Prediction Results (TTA Averaged) ---")
    print("Probabilities:", {c: f"{p*100:.2f}%" for c, p in zip(CLASSES, pred)})
    print(f"\nPredicted Variety: {CLASSES[idx]} ({conf:.2f}%)")

if __name__ == "__main__":
    # Create an argument parser
    parser = argparse.ArgumentParser(description="Classify a durian variety from an image.")
    # Add a required argument for the image path
    parser.add_argument(
        "image_path", 
        type=str, 
        help="The full path to the test image."
    )
    
    args = parser.parse_args()
    main(args.image_path)