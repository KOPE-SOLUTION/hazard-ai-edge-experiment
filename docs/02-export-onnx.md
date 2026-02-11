# Export YOLO (.pt) to ONNX

The easiest way is to use the command `yolo export`.

```sh
yolo export model=yolo11m-pose.pt format=onnx imgsz=640 opset=12 simplify=True
```

> If you use a different image size during the actual run (e.g., 960), change imgsz= to match during export.

<br>

Test that ONNX is running correctly (before continuing the conversion).

```sh
python - << 'PY'
import onnxruntime as ort
sess = ort.InferenceSession("yolo11m-pose.onnx", providers=["CPUExecutionProvider"])
print("Inputs:", [i.name+str(i.shape) for i in sess.get_inputs()])
print("Outputs:", [o.name+str(o.shape) for o in sess.get_outputs()])
PY
```

If it shows **"Inputs/Outputs"**, it means ONNX has loaded the files.

