
# Troubleshooting Guide

This document lists real-world issues encountered during the workflow:

PyTorch (.pt) → ONNX → TensorFlow → TFLite → INT8 → EdgeTPU → Raspberry Pi

Each issue includes symptoms, root cause, and solution.

---

## 1) onnxsim build failed: Could not find "cmake" executable

### Symptom
```
AssertionError: Could not find "cmake" executable!
```

### Cause
CMake and build tools are not installed on the system.

### Solution
```bash
sudo apt update
sudo apt -y install cmake build-essential
pip install onnxsim
```

---

## 2) Ultralytics config directory not writable

### Symptom
```
WARNING ⚠️ user config directory '/home/.../.config/Ultralytics' is not writable
```

### Cause
The default Ultralytics config directory does not have write permissions.

### Solution
```bash
mkdir -p ~/.config/Ultralytics
echo 'export YOLO_CONFIG_DIR="$HOME/.config/Ultralytics"' >> ~/.bashrc
source ~/.bashrc
```

---

## 3) TFLite model is still float32 (not INT8)

### Symptom
```
Input dtype: float32
quantization: (0.0, 0)
```

### Cause
- Representative dataset was not provided
- INT8 ops were not enforced
- Calibration images missing

### Solution
Ensure the converter includes:

```python
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
```

Also confirm calibration images exist in `calib_images/`.

---

## 4) Edge TPU compiler says model is not fully quantized

### Symptom
```
Model not fully quantized
```

### Cause
Some layers remain float32 or float16.

### Solution
Re-run full integer quantization and verify:

```bash
python scripts/check_tflite_io.py
```

The dtype must be `int8` before compiling.

---

## 5) edgetpu_compiler not found

### Symptom
```
command not found: edgetpu_compiler
```

### Cause
Edge TPU compiler not installed.

### Solution
Install from official Coral repository:
https://coral.ai/docs/edgetpu/compiler/

Verify installation:
```bash
which edgetpu_compiler
```

---

## 6) Model compiled but many ops run on CPU

### Symptom
Compiler summary shows partial TPU mapping.

### Cause
- Unsupported operations for Edge TPU
- Dynamic shapes
- Unsupported post-processing layers

### Note
Partial TPU usage is still valid but performance may be reduced.

---

## 7) Raspberry Pi: NumPy 2.x conflict with tflite-runtime

### Symptom
```
compiled against NumPy 1.x
```

### Cause
tflite-runtime built against NumPy 1.x but system has NumPy 2.x installed.

### Solution
Inside Raspberry Pi virtual environment:

```bash
pip uninstall -y numpy
pip install numpy==1.26.4
pip install tflite-runtime==2.13.0 --no-deps
```

---

## 8) invoke() dtype mismatch error

### Symptom
```
ValueError: Cannot set tensor: dtype mismatch
```

### Cause
Model expects INT8 but float32 input was provided.

### Solution
Convert input before inference:

```python
x = (x.astype(np.int16) - 128).astype(np.int8)
```

---

## 9) WSL performance slow under /mnt/c

### Symptom
Model export or conversion is slow.

### Cause
I/O overhead when working inside Windows-mounted filesystem.

### Solution
Move project to WSL native filesystem:

```bash
cd ~/work
```

---

## 10) onnx2tf fails on Python 3.12

### Cause
Some TensorFlow tooling has limited compatibility with Python 3.12.

### Solution
Use Python 3.10 or 3.11:

```bash
sudo apt install python3.11 python3.11-venv
python3.11 -m venv .venv-tf
```

---

# Final Recommendations

- Do NOT commit large model files to Git.
- Always verify dtype before Edge TPU compilation.
- Keep ONNX and TensorFlow environments separated.
- Use real-world calibration images for best INT8 accuracy.
