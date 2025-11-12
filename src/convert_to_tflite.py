import tensorflow as tf
import os
from pathlib import Path

# --- Configuration ---
# Define your project paths
BASE_DIR = Path("C:/Users/jeona/OneDrive/Documents/GitHub/DurAIn")
INPUT_MODEL_DIR = BASE_DIR / "models"
OUTPUT_TFLITE_DIR = BASE_DIR / "tflite_models" # A new folder for your final models

# Create the output directory if it doesn't exist
os.makedirs(OUTPUT_TFLITE_DIR, exist_ok=True)

# --- List of models to convert ---
# (Input .keras file, Output .tflite file)
models_to_convert = [
    ("ripeness_b0_best.keras", "ripeness_model.tflite"),
    ("variety_b0_best.keras", "variety_model.tflite")
]

print(f"🚀 Starting TFLite conversion...")
print(f"   Input Keras models from: {INPUT_MODEL_DIR}")
print(f"   Output TFLite models to: {OUTPUT_TFLITE_DIR}\n")

for model_name, tflite_name in models_to_convert:
    keras_model_path = INPUT_MODEL_DIR / model_name
    tflite_model_path = OUTPUT_TFLITE_DIR / tflite_name

    print(f"--- Converting {model_name} ---")
    
    # 1. Load the Keras Model
    if not keras_model_path.exists():
        print(f"❌ ERROR: Model not found: {keras_model_path}")
        print("   Please make sure you have trained this model.\n")
        continue
        
    print(f"   1/4: Loading Keras model: {keras_model_path}")
    try:
        model = tf.keras.models.load_model(keras_model_path)
    except Exception as e:
        print(f"❌ ERROR: Failed to load model. {e}\n")
        continue
    
    # 2. Create a TFLiteConverter
    print("   2/4: Creating TFLite converter...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # 3. Add Optimizations (Quantization)
    # This makes the model smaller and faster for mobile
    print("   3/4: Applying default optimizations (quantization)...")
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # 4. Convert and Save the Model
    print("   4/4: Converting and saving...")
    try:
        tflite_model = converter.convert()
        
        with open(tflite_model_path, 'wb') as f:
            f.write(tflite_model)
            
        print(f"✅ SUCCESS! Saved to: {tflite_model_path}\n")
    except Exception as e:
        print(f"❌ ERROR: Failed to convert model. {e}\n")


print("--- 🎉 All models converted! ---")