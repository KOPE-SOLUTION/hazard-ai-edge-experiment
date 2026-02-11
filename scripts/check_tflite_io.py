import tensorflow as tf

m = "yolo11m-pose_int8.tflite"
intr = tf.lite.Interpreter(model_path=m)
intr.allocate_tensors()
inp = intr.get_input_details()[0]
out = intr.get_output_details()[0]
print("Model:", m)
print("Input:", inp["shape"], inp["dtype"], inp["quantization"])
print("Output:", out["shape"], out["dtype"], out["quantization"])
