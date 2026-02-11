#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run an INT8 TFLite model on CPU (sanity check).

Usage:
  python run_tflite_int8_image.py <model_int8.tflite> <image.jpg> [threads]

Example:
  python run_tflite_int8_image.py yolo11m-pose_int8.tflite data_test.jpg 4

Notes:
- This script does NOT post-process YOLO outputs.
- It only checks that inference works and prints timing + basic output stats.
"""

import sys
import time
import numpy as np
from PIL import Image

try:
    import tensorflow as tf
except Exception as e:
    raise SystemExit(
        "TensorFlow is required for this script. Install with: pip install tensorflow\n"
        f"Original error: {e}"
    )

def to_int8_input(img_uint8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image [H,W,3] to int8 with zero-point -128 (common for EdgeTPU-style models)."""
    x = (img_uint8.astype(np.int16) - 128).astype(np.int8)
    return x

def main():
    if len(sys.argv) < 3:
        print(__doc__.strip())
        return 2

    model_path = sys.argv[1]
    image_path = sys.argv[2]
    threads = int(sys.argv[3]) if len(sys.argv) >= 4 else 4

    interpreter = tf.lite.Interpreter(model_path=model_path, num_threads=threads)
    interpreter.allocate_tensors()

    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    h, w = int(inp["shape"][1]), int(inp["shape"][2])

    img = Image.open(image_path).convert("RGB").resize((w, h))
    img_u8 = np.asarray(img, dtype=np.uint8)

    # If model expects int8 input, convert. If it expects uint8, you can skip conversion.
    if inp["dtype"] == np.int8:
        x = to_int8_input(img_u8)
    else:
        x = img_u8

    x = np.expand_dims(x, axis=0)  # [1, H, W, 3]

    t0 = time.time()
    interpreter.set_tensor(inp["index"], x)
    interpreter.invoke()
    y = interpreter.get_tensor(out["index"])
    dt_ms = (time.time() - t0) * 1000.0

    print("Model:", model_path)
    print("Image:", image_path)
    print("Input :", inp["shape"], inp["dtype"], "quant=", inp.get("quantization"))
    print("Output:", out["shape"], out["dtype"], "quant=", out.get("quantization"))
    print("Time  :", round(dt_ms, 2), "ms")
    print("Out stats:", "shape=", y.shape, "dtype=", y.dtype, "min=", int(y.min()), "max=", int(y.max()))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
