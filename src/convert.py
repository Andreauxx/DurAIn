import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models
import os
import warnings
import shutil # Import shutil for deleting the temporary directory
import sys # Import sys to get __file__ path

# === GLOBAL FIX ===
# Keep this! It forces the older, more stable converter.
print("Using legacy TFLite converter to avoid MLIR bugs.")
os.environ["TF_USE_LEGACY_CONVERTER"] = "1"

# Optional: Suppress TensorFlow warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings('ignore', category=UserWarning, module='tensorflow')

# === NEW PATHING FIX ===
# Get the absolute path to the project root directory (DURAIN)
# __file__ is .../DurAIn/src/models/convert.py
# SCRIPT_DIR is .../DurAIn/src/models
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    SCRIPT_DIR = os.path.abspath(os.getcwd()) # Fallback for interactive interpreters
# SRC_DIR is .../DurAIn/src
SRC_DIR = os.path.dirname(SCRIPT_DIR)
# BASE_DIR is .../DurAIn
BASE_DIR = os.path.dirname(SRC_DIR)

print(f"Project Base Directory set to: {BASE_DIR}")
# === END NEW PATHING FIX ===


# --- Helper Function to build a clean model ---
def create_inference_model(img_size=(224, 224), num_classes=3, dropout_rate=0.4):
    """
    Creates the 'inference-only' model architecture.
    """
    base_model = EfficientNetB0(
        include_top=False, 
        input_shape=img_size + (3,), 
        weights=None,  # weights loaded manually
        name="efficientnetb0"
    )
    
    inputs = layers.Input(shape=img_size + (3,))
    x = tf.keras.applications.efficientnet.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="dense")(x) 
    
    inference_model = models.Model(inputs, outputs)
    return inference_model

# --- Main Conversion Function ---
def convert_model(keras_file, tflite_file, img_size, num_classes, dropout_rate):
    """
    Loads a .keras model, saves it as a SavedModel, and then converts
    that SavedModel to TFLite Float32 (max accuracy).
    """
    print("-" * 50)
    print(f"🔄 Processing: {keras_file}")

    if not os.path.exists(keras_file):
        print(f"❌ ERROR: File not found: {keras_file}")
        print("Please check the file path and name.")
        return

    print("📦 Loading trained model...")
    # --- FIX: Added custom_objects argument to handle potential custom layers/activations ---
    # Although EfficientNetB0 is standard, sometimes 'silu' (swish) needs to be registered
    full_model = load_model(keras_file, custom_objects={"swish": tf.nn.swish})

    print("🧠 Creating clean inference model...")
    inference_model = create_inference_model(img_size, num_classes, dropout_rate)

    print("📋 Copying trained weights...")
    try:
        inference_model.get_layer('efficientnetb0').set_weights(
            full_model.get_layer('efficientnetb0').get_weights()
        )
        inference_model.get_layer('dense').set_weights(
            full_model.get_layer('dense').get_weights()
        )
    except ValueError as e:
        print(f"\n--- ERROR ---")
        print(f"Could not copy weights. Layer names might have changed: {e}")
        return

    # --- NEW STEP: Save as SavedModel first ---
    # This is the crucial workaround.
    saved_model_dir = os.path.join(BASE_DIR, "temp_saved_model") # Use BASE_DIR
    if os.path.exists(saved_model_dir):
        print(f"🗑️ Deleting old temp directory: {saved_model_dir}")
        shutil.rmtree(saved_model_dir) # Remove old directory if it exists
        
    print(f"💾 Saving to temporary SavedModel format at: {saved_model_dir}")
    inference_model.save(saved_model_dir, save_format="tf")

    # === MODIFIED STEP: Convert from SavedModel (not Keras model) ===
    print(f"🧾 Converting from SavedModel to Float32 TFLite...")
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    
    # We still disable optimizations to guarantee it works and for max accuracy
    # converter.optimizations = [tf.lite.Optimize.DEFAULT] # Keep this commented out
    
    tflite_model_float32 = converter.convert()
    
    with open(tflite_file, "wb") as f:
        f.write(tflite_model_float32)

    # --- Clean up the temporary directory ---
    if os.path.exists(saved_model_dir):
        shutil.rmtree(saved_model_dir)
        
    print(f"✅ Success! Saved: {tflite_file}")
    print(f"🧹 Cleaned up temporary directory.")
    print("-" * 50)


# === Execute conversions ===
if __name__ == "__main__":
    
    # --- THIS IS THE CORRECTED SECTION ---
    # We now use the 'BASE_DIR' variable to build the correct, absolute paths.
    
    # Define the models directory relative to the BASE_DIR
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    print(f"Looking for Keras models in: {MODELS_DIR}")
    
    # 1. Convert Ripeness Model
    convert_model(
        keras_file=os.path.join(MODELS_DIR, "ripeness_model_balanced_final.keras"),
        tflite_file=os.path.join(MODELS_DIR, "ripeness_model.tflite"),
        img_size=(224, 224),
        num_classes=3,  # unripe, ripe, overripe
        dropout_rate=0.3
    )

    # 2. Convert Variety Model
    convert_model(
        keras_file=os.path.join(MODELS_DIR, "variety_model_b0_virtual_bg.keras"),
        tflite_file=os.path.join(MODELS_DIR, "variety_model.tflite"),
        img_size=(224, 224),
        num_classes=3,  # Arancillo, D101, Puyat
        dropout_rate=0.4
    )
    
    print("🎉 All models converted.")