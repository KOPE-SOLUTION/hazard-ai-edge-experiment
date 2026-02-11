# Smoke test

## Run 1 image (invoke function confirmed)

**Send an image from WSL to Pi (on a Windows/WSL machine)** using the command: `scp calib_images/coco_val2017_0102.jpg solokope@192.168.1.125:~/hazard_ai/data_test.jpg`

**Run inference image 1 on Pi (in venv)**

First, install pillow using `pip install pillow`, then type the command:

```sh
cd ~/hazard_ai
source venv/bin/activate

python - << 'PY'
import numpy as np
from PIL import Image
from tflite_runtime.interpreter import Interpreter
import time

MODEL="models/yolo_pose/yolo11m-pose_int8.tflite"
IMG="data_test.jpg"

intr=Interpreter(model_path=MODEL, num_threads=4)
intr.allocate_tensors()
inp=intr.get_input_details()[0]
out=intr.get_output_details()[0]

h,w = inp["shape"][1], inp["shape"][2]
img = Image.open(IMG).convert("RGB").resize((w,h))
x = np.asarray(img, dtype=np.uint8)

# input quant: scale=1/255, zero=-128  => int8 = uint8 - 128
x = (x.astype(np.int16) - 128).astype(np.int8)
x = np.expand_dims(x, axis=0)

t0=time.time()
intr.set_tensor(inp["index"], x)
intr.invoke()
y = intr.get_tensor(out["index"])
dt=(time.time()-t0)*1000

print("invoke ms:", round(dt,2))
print("output:", y.shape, y.dtype, "min/max:", int(y.min()), int(y.max()))
PY
```

If you see `invoke ms:` and the output shows min/max, it means it's running successfully.