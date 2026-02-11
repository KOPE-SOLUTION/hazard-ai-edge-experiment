import os, glob
import numpy as np
import tensorflow as tf
from PIL import Image

SAVED_MODEL_DIR = "yolo11m_pose_savedmodel"
CALIB_DIR = "calib_images"
OUT_TFLITE = "yolo11m-pose_int8.tflite"
IMG_SIZE = 640  # Match the export size (imgsz=640)

def representative_dataset():
    paths = sorted(glob.glob(os.path.join(CALIB_DIR, "*.jpg")) + glob.glob(os.path.join(CALIB_DIR, "*.png")))
    if not paths:
        raise SystemExit(f"No calibration images found in {CALIB_DIR}/ (jpg/png)")
    # Use the first 200 images (adjustable).
    for p in paths[:200]:
        img = Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        x = np.asarray(img, dtype=np.float32) / 255.0
        x = np.expand_dims(x, axis=0)  # [1, H, W, 3]
        yield [x]

converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_MODEL_DIR)

# Set to Full Integer (Edge TPU friendly)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset

# Force I/O to be int8 (or uint8, but int8 is preferred with Edge TPUs).
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()
with open(OUT_TFLITE, "wb") as f:
    f.write(tflite_model)

print("Wrote:", OUT_TFLITE)
