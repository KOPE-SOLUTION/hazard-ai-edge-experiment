# 05 : Compile TFLite INT8 for Google Coral Edge TPU

This step converts a **full-integer INT8 TFLite** model into an Edge TPU compiled model
(`*_edgetpu.tflite`) using `edgetpu_compiler`.

> Prerequisite: You already have `yolo11m-pose_int8.tflite`  
> Important: Edge TPU requires **full integer quantization** (INT8). Float32 / Float16 will not compile.

---

## 1) Verify the input/output is INT8

Run this on your machine (WSL/PC or Raspberry Pi):

```sh
python - << 'PY'
import tensorflow as tf
m="yolo11m-pose_int8.tflite"
intr=tf.lite.Interpreter(model_path=m)
intr.allocate_tensors()
inp=intr.get_input_details()[0]
out=intr.get_output_details()[0]
print("Input :", inp["dtype"], inp["quantization"])
print("Output:", out["dtype"], out["quantization"])
PY
```

Expected:
- dtype should be `int8` (or sometimes `uint8`)
- quantization scale/zero-point should NOT be (`0.0, 0`)

If it is still `float32` go back to `docs/04-int8-quantization.md`