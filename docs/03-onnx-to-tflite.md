# ONNX to tflite.md

## 1. Convert ONNX to TensorFlow SavedModel

Installation: `pip install onnx2tf`

Conversion: `onnx2tf -i yolo11m-pose.onnx -o yolo11m_pose_savedmodel`

Generally, this will create a **SavedModel folder** and sometimes also generate a **.tflite file** (depending on the option/version).

---

## 2. Convert SavedModel → TFLite (Most reliable with our own command)

Create the file `to_tflite.py`:

```py
import tensorflow as tf

saved_model_dir = "yolo11m_pose_savedmodel"
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)

# โหมดพื้นฐาน (float32) — ง่ายสุดก่อน
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()
open("yolo11m-pose.tflite", "wb").write(tflite_model)
print("Wrote: yolo11m-pose.tflite")
```

Running `python to_tflite.py` will return `yolo11m-pose.tflite`.

---

## 3. Test if TFLite opens.

```sh
python - << 'PY'
import tensorflow as tf
interpreter = tf.lite.Interpreter(model_path="yolo11m-pose.tflite")
interpreter.allocate_tensors()
print("OK, inputs:", interpreter.get_input_details())
print("OK, outputs:", interpreter.get_output_details())
PY
```