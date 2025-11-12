import argparse
import sys
import os
import io
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf
import librosa
import librosa.display
import matplotlib.pyplot as plt

# --- Config ---
BASE_DIR = Path("C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn")
MODEL_PATH = BASE_DIR / "models" / "sound_mfcc_b0_best.keras"
IMG_TARGET_SIZE = (224, 224)
CLASSES = ["ripe", "unripe"] # Alphabetical, from your training log

# --- Audio Config (Must match your training) ---
SAMPLE_RATE = 22050
CLIP_MARGIN = 0.2
AMPLITUDE_THRESHOLD = 0.05
N_MFCC = 40

# --- Helper Function 1: Detect Taps (Copied from your script) ---
def detect_taps(y, sr, threshold=0.05):
    y = y / (np.max(np.abs(y)) + 1e-6)
    frame_length = int(0.02 * sr)
    hop_length = int(0.01 * sr)
    energy = np.array([
        np.sum(np.abs(y[i:i+frame_length])) 
        for i in range(0, len(y), hop_length)
    ])
    if energy.size == 0: return []
    energy = energy / (np.max(energy) + 1e-6)
    peaks = librosa.util.peak_pick(
        energy, pre_max=3, post_max=3, pre_avg=3, post_avg=3, delta=threshold, wait=5
    )
    times = np.array(peaks) * hop_length / sr
    return times

# --- Helper Function 2: Convert MFCC data to an Image Array ---
def mfcc_to_image_array(mfcc_data, sr):
    """
    Replicates the exact image-generation process from your
    training script, but does it all in-memory.
    """
    S_dB = librosa.power_to_db(mfcc_data, ref=np.max)
    
    # Create a plot and save it to a byte buffer
    buf = io.BytesIO()
    plt.figure(figsize=(3, 3))
    librosa.display.specshow(S_dB, sr=sr, cmap="magma")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # Read the image back from the buffer using PIL
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    
    # Resize to the model's expected input
    img = img.resize(IMG_TARGET_SIZE, Image.BILINEAR)
    
    # Convert PIL image to NumPy array (0-255)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    return img_array.astype("float32")

# --- Main Function ---
def main(audio_path):
    # 1. Load Model
    if not MODEL_PATH.exists():
        print(f"❌ ERROR: Model not found: {MODEL_PATH}")
        sys.exit(1)
        
    print(f"🚀 Loading model from {MODEL_PATH}...")
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ ERROR: Failed to load model: {e}")
        sys.exit(1)

    # 2. Load Audio File
    print(f"🔬 Loading audio file: {audio_path}")
    try:
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
    except Exception as e:
        print(f"❌ ERROR: Failed to load audio: {e}")
        sys.exit(1)

    # 3. Find Taps
    print("⚡ Detecting taps...")
    taps = detect_taps(y, sr, threshold=AMPLITUDE_THRESHOLD)
    if len(taps) == 0:
        print("❌ ERROR: No taps detected in this audio file.")
        sys.exit(1)
        
    print(f"   Found {len(taps)} taps. Analyzing the first tap at {taps[0]:.2f}s...")
    
    # 4. Extract Clip
    t = taps[0]
    start = int((t - CLIP_MARGIN) * sr)
    end = int((t + CLIP_MARGIN) * sr)
    clip = y[max(0, start):min(len(y), end)]

    if len(clip) < 2048:
        print("❌ ERROR: Audio clip is too short to analyze.")
        sys.exit(1)

    # 5. Generate MFCC and convert to Image
    print("🧠 Generating MFCC and converting to image...")
    mfcc_data = librosa.feature.mfcc(y=clip, sr=sr, n_mfcc=N_MFCC)
    image_array = mfcc_to_image_array(mfcc_data, sr)
    
    # 6. Preprocess and Predict
    x = np.expand_dims(image_array, axis=0) # Create a batch of 1
    pred = model.predict(x, verbose=0)[0]

    # 7. Show Results
    idx = int(np.argmax(pred))
    conf = float(np.max(pred)) * 100

    print("\n--- 🌟 Prediction Results ---")
    print("   Probabilities:")
    for i, c in enumerate(CLASSES):
        print(f"      {c.title()}: {pred[i]*100:.2f}%")
        
    print(f"\n   🏆 Final Prediction: {CLASSES[idx].upper()} ({conf:.2f}%)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify durian ripeness from a .wav file.")
    parser.add_argument(
        "audio_path", 
        type=str, 
        help="The full path to the test .wav file."
    )
    
    args = parser.parse_args()
    main(args.audio_path)