import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import random
from pathlib import Path

# --- CONFIG ---
# 1. Base path to your new sound folder
BASE_SOUND_DIR = "C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn/data/acoustic"

# 2. Point to the ripe/unripe folders INSIDE the acoustic folder
INPUT_DIRS = {
    "ripe": os.path.join(BASE_SOUND_DIR, "riped"),
    "unripe": os.path.join(BASE_SOUND_DIR, "unriped")
}
# 3. This is the "master" folder for your sound images
OUTPUT_DIR = "C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn/dataset_master/sound_spectrograms"
SAMPLE_RATE = 22050
CLIP_MARGIN = 0.2  # seconds before/after peak
AUG_PER_TAP = 4    # Create 4 new versions of each tap
AMPLITUDE_THRESHOLD = 0.05 # Lower threshold to ensure taps are found

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
print(f"🚀 Starting Spectrogram Generation...")
print(f"   Outputting to: {OUTPUT_DIR}")

# === AUGMENTATION ===
def augment_audio(y, sr):
    choice = random.choice(["pitch", "stretch", "noise", "shift"])
    if choice == "pitch":
        return librosa.effects.pitch_shift(y=y, sr=sr, n_steps=random.uniform(-2, 2))
    elif choice == "stretch":
        rate = random.uniform(0.8, 1.2)
        try:
            y_stretch = librosa.effects.time_stretch(y, rate=rate)
            # Ensure the stretched audio is the same length as the original
            return librosa.util.fix_length(data=y_stretch, size=len(y))
        except: 
            return y
    elif choice == "noise":
        noise_amp = 0.005 * np.random.uniform() * np.amax(y)
        return y + noise_amp * np.random.normal(size=y.shape[0])
    elif choice == "shift":
        shift_range = int(sr * 0.1)
        shift = np.random.randint(-shift_range, shift_range)
        return np.roll(y, shift)
    return y

# === SAVE MEL SPECTROGRAM ===
def save_mel_spectrogram(y, sr, out_path):
    # Only generate spectrogram if the clip is long enough
    if len(y) < 2048: # 2048 is n_fft, a common default
        print(f"   ⚠️ Skipping short clip (len {len(y)}) for {out_path}")
        return False
        
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    S_dB = librosa.power_to_db(S, ref=np.max)
    plt.figure(figsize=(3, 3))
    librosa.display.specshow(S_dB, sr=sr, cmap="magma")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(out_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    return True

# === TAP DETECTION ===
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
    print(f"   ⚡ Energy peaks found: {len(times)}")
    return times

# === MAIN LOOP ===
total_images = 0
for label, folder in INPUT_DIRS.items():
    print(f"\n🔄 Processing {label} sounds in: {folder}...")
    out_class_dir = os.path.join(OUTPUT_DIR, label)
    os.makedirs(out_class_dir, exist_ok=True)
    
    if not os.path.exists(folder):
        print(f"   ❌ ERROR: Folder not found: {folder}. Skipping.")
        continue

    for file in os.listdir(folder):
        if not file.endswith((".wav", ".mp3")):
            continue
        path = os.path.join(folder, file)
        
        try:
            y, sr = librosa.load(path, sr=SAMPLE_RATE)
        except Exception as e:
            print(f"   ❌ Error loading {file}: {e}")
            continue

        taps = detect_taps(y, sr, threshold=AMPLITUDE_THRESHOLD)
        print(f"→ {file}: detected {len(taps)} taps")

        for i, t in enumerate(taps):
            start = int((t - CLIP_MARGIN) * sr)
            end = int((t + CLIP_MARGIN) * sr)
            clip = y[max(0, start):min(len(y), end)]

            base_name = f"{os.path.splitext(file)[0]}_tap{i}"
            
            # 1. Save the original tap
            out_path = os.path.join(out_class_dir, f"{base_name}.png")
            saved_ok = save_mel_spectrogram(clip, sr, out_path)
            
            if saved_ok:
                total_images += 1
                # 2. Save augmentations ONLY if original was saved
                for j in range(AUG_PER_TAP):
                    y_aug = augment_audio(clip, sr)
                    out_aug = os.path.join(out_class_dir, f"{base_name}_aug{j}.png")
                    save_mel_spectrogram(y_aug, sr, out_aug)
                    total_images += 1

print(f"\n✅ DONE! Generated {total_images} total spectrogram images in '{OUTPUT_DIR}'.")