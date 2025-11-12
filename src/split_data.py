import os
import random
import shutil

# --- 1. CONFIGURATION ---
#
# ** HOW TO USE: **
# 1. To split ripeness data, use the "RIPENESS PATHS"
# 2. To split variety data, use the "VARIETY PATHS"
# 3. To split sound data, use the "SOUND PATHS"
#
# Just copy the two lines you need into the "ACTIVE PATHS" section below.
#

# --- ACTIVE PATHS (EDIT THESE) ---
# I have updated this section to point to your new sound MFCCs
INPUT_DATA_DIR = "C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn/dataset_master/sound_mfccs"
OUTPUT_SPLIT_DIR = "C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn/data_split/sound_mfcc_split"
# -----------------------------------


# --- PATHS FOR RUN 1 (Ripeness) ---
# INPUT_DATA_DIR = "C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn/data/ripeness"
# OUTPUT_SPLIT_DIR = "C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn/data_split/ripeness_split"

# --- PATHS FOR RUN 2 (Variety) ---
# INPUT_DATA_DIR = "C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn/data/variety"
# OUTPUT_SPLIT_DIR = "C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn/data_split/variety_split"

# --- PATHS FOR RUN 3 (Sound - Spectrograms) ---
# INPUT_DATA_DIR = "C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn/dataset_master/sound_spectrograms"
# OUTPUT_SPLIT_DIR = "C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn/data_split/sound_split"

# --- PATHS FOR RUN 4 (Sound - MFCCs) ---
# INPUT_DATA_DIR = "C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn/dataset_master/sound_mfccs"
# OUTPUT_SPLIT_DIR = "C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn/data_split/sound_mfcc_split"


# --- SCRIPT SETTINGS (Leave these) ---
SPLIT_RATIO = (0.8, 0.1, 0.1)  # 80% train, 10% validation, 10% test
RANDOM_SEED = 42
# -------------------------------------

random.seed(RANDOM_SEED)

# Clean up the output directory if it already exists
if os.path.exists(OUTPUT_SPLIT_DIR):
    print(f"🧹 Cleaning old directory: {OUTPUT_SPLIT_DIR}")
    shutil.rmtree(OUTPUT_SPLIT_DIR)

print(f"🚀 Starting split for: {INPUT_DATA_DIR}")
print(f"   Outputting to: {OUTPUT_SPLIT_DIR}\n")

# Get all class names (e.g., 'ripe', 'unripe')
try:
    class_names = [d for d in os.listdir(INPUT_DATA_DIR) if os.path.isdir(os.path.join(INPUT_DATA_DIR, d))]
    if not class_names:
        raise FileNotFoundError
except FileNotFoundError:
    print(f"❌ ERROR: Input directory not found or is empty.")
    print(f"Please check that '{INPUT_DATA_DIR}' exists and contains class folders.")
    exit()

# Loop through each class folder
for class_name in class_names:
    print(f"   Processing class: {class_name}")
    class_path = os.path.join(INPUT_DATA_DIR, class_name)
    
    # Create new subfolders in train/val/test
    train_class_dir = os.path.join(OUTPUT_SPLIT_DIR, "train", class_name)
    val_class_dir = os.path.join(OUTPUT_SPLIT_DIR, "val", class_name)
    test_class_dir = os.path.join(OUTPUT_SPLIT_DIR, "test", class_name)
    
    os.makedirs(train_class_dir, exist_ok=True)
    os.makedirs(val_class_dir, exist_ok=True)
    os.makedirs(test_class_dir, exist_ok=True)
    
    # Get all image files
    all_files = [f for f in os.listdir(class_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
    random.shuffle(all_files)
    
    # Calculate split sizes
    n_total = len(all_files)
    n_train = int(n_total * SPLIT_RATIO[0])
    n_val = int(n_total * SPLIT_RATIO[1])
    
    # Get file lists for each split
    train_files = all_files[:n_train]
    val_files = all_files[n_train : n_train + n_val]
    test_files = all_files[n_train + n_val:] # The rest go to test

    # Function to copy files
    def copy_files(files, split_dir):
        for f in files:
            shutil.copy(
                os.path.join(class_path, f),
                os.path.join(split_dir, f)
            )
            
    # Copy files to their new homes
    copy_files(train_files, train_class_dir)
    copy_files(val_files, val_class_dir)
    copy_files(test_files, test_class_dir)
    
    print(f"     Total: {n_total} -> Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")

print("\n✅ Data splitting complete.")