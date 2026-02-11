import onnxruntime as ort

m = "yolo11m-pose.onnx"
sess = ort.InferenceSession(m, providers=["CPUExecutionProvider"])
print("Model:", m)
print("Inputs:")
for i in sess.get_inputs():
    print(" -", i.name, i.shape, i.type)
print("Outputs:")
for o in sess.get_outputs():
    print(" -", o.name, o.shape, o.type)
