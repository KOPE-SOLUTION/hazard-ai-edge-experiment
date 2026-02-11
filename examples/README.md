# Examples

Minimal runnable scripts for **sanity checks** and **benchmarking** of exported models from this repo.

These examples focus on:
- Loading the model
- Preparing the input tensor (INT8-friendly)
- Running `invoke()`
- Printing inference time and basic output stats

> Note: These scripts **do not** include YOLO pose post-processing (decoding keypoints, NMS, drawing skeletons).  
> They are meant to confirm the runtime works and to capture baseline performance numbers.

---

## Files

- `run_tflite_int8_image.py` — Run an **INT8 TFLite** model on CPU (TensorFlow Lite runtime).
- `run_edgetpu_image.py` — Run an **EdgeTPU-compiled** TFLite model on Coral USB Accelerator.

---

## Quickstart

### 1) Install dependencies (choose one)

**Option A: PC/WSL (TensorFlow)**
```bash
pip install tensorflow pillow numpy
```

**Option B: Raspberry Pi (tflite-runtime + Coral)**
```bash
pip install pillow numpy
pip install tflite-runtime
# plus Coral Edge TPU runtime installed system-wide (libedgetpu)
```

> If you see NumPy version conflicts on Raspberry Pi, follow `docs/troubleshooting.md`.

---

## Run INT8 TFLite on CPU

```bash
python examples/run_tflite_int8_image.py path/to/model_int8.tflite path/to/image.jpg
```

---

## Run EdgeTPU model (Coral)

```bash
python examples/run_edgetpu_image.py path/to/model_int8_edgetpu.tflite path/to/image.jpg
```

---

## Results (fill later)

Record your measurements here after testing on your hardware.

| Date | Device | Runtime | Model | Input Size | Threads | Delegate | Avg Inference (ms) | FPS | Notes |
|------|--------|---------|-------|------------|---------|----------|--------------------|-----|-------|
|      |        |         |       |            |         |          |                    |     |       |
|      |        |         |       |            |         |          |                    |     |       |
|      |        |         |       |            |         |          |                    |     |       |

---

## Tips

- Keep `imgsz` consistent with export (e.g., **640x640**).
- Use representative images similar to real deployment conditions for the best INT8 accuracy.
- If EdgeTPU compilation is partial (CPU fallback ops), performance will be lower.
