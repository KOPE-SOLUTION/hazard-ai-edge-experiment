import tensorflow as tf

saved_model_dir = "yolo11m_pose_savedmodel"
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)

# Basic mode (float32) — the easiest first.
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()
open("yolo11m-pose.tflite", "wb").write(tflite_model)
print("Wrote: yolo11m-pose.tflite")
