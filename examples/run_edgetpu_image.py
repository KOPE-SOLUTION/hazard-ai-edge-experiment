#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run an EdgeTPU-compiled TFLite model on Coral USB Accelerator (sanity check).

Usage:
  python run_edgetpu_image.py <model_edgetpu.tflite> <image.jpg> [threads]

Example:
  python run_edgetpu_image.py yolo11m-pose_int8_edgetpu.tflite data_test.jpg 4

Requirements:
- Coral Edge TPU runtime installed (libedgetpu)
- Python package: tflite-runtime
- pillow, numpy

Notes:
- This script does NOT post-process YOLO outputs.
- It only checks that inference works and prints timing + basic output stats.
"""

import sys
import time
import numpy as np
from PIL import Image

try:
    from tflite_runtime.interpreter import Interpreter, load_delegate
except Exception as e:
    raise SystemExit(
        "tflite-runtime is required. Install with: pip install tflite-runtime\n"
        f"Original error: {e}"
    )

def to_int8_input(img_uint8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image [H,W,3] to int8 with zero-point -128."""
    x = (img_uint8.astype(np.int16) - 128).astype(np.int8)
    return x

def main():
    if len(sys.argv) < 3:
        print(__doc__.strip())
        return 2

    model_path = sys.argv[1]
    image_path = sys.argv[2]
    threads = int(sys.argv[3]) if len(sys.argv) >= 4 else 4

    interpreter = Interpreter(
        model_path=model_path,
        num_threads=threads,
        experimental_delegates=[load_delegate("libedgetpu.so.1")],
    )
    interpreter.allocate_tensors()

    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    h, w = int(inp["shape"][1]), int(inp["shape"][2])

    img = Image.open(image_path).convert("RGB").resize((w, h))
    img_u8 = np.asarray(img, dtype=np.uint8)

    if inp["dtype"] == np.int8:
        x = to_int8_input(img_u8)
    else:
        x = img_u8

    x = np.expand_dims(x, axis=0)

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
