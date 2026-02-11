# Raspberry Pi Setup

## Move INT8 models to Raspberry Pi

Before moving, create a folder on the Raspberry Pi using the following command: `sh mkdir -p ~/hazard_ai/models/yolo_pose`

Then, in WSL, type the command: `sh scp yolo11m-pose_int8.tflite solokope@192.168.1.125:~/hazard_ai/models/yolo_pose/yolo11m-pose_int8.tflite`

---

## On Raspberry Pi: Install a lightweight and reliable runtime.

**(Preventive use)** Install tflite_runtime from apt**

```sh
cd ~/hazard_ai
python3 -m venv venv
source venv/bin/activate
python -m pip install -U pip
```

<br>

**Install the latest version of tflite-runtime "matching the archetype"**, type the command : `sh pip install --upgrade tflite-runtime`

<br>

**Test that the new runtime is being used**, type the command : `sh python -c "import tflite_runtime; import tflite_runtime.interpreter as I; import sys; print(tflite_runtime.__file__)"`

Should point to: `~/hazard_ai/venv/lib/...` not `/usr/lib/python3/dist-packages/...`

---

## Load the model (in venv)

**To prevent NumPy 2.0.2 conflicts with tflite-runtime (compiled with NumPy 1.x)**

Run the following line by line (in venv):

```sh
cd ~/hazard_ai
source venv/bin/activate

pip uninstall -y numpy
pip install "numpy==1.26.4"

# Prevent numpy from jumping back to 2.x
pip install "tflite-runtime==2.13.0" --no-deps
```

Check :
```sh
python -c "import numpy as np; print('numpy', np.__version__)"
python -c "import tflite_runtime; print('tflite', tflite_runtime.__file__)"
```

```sh
python - << 'PY'
from tflite_runtime.interpreter import Interpreter
m="models/yolo_pose/yolo11m-pose_int8.tflite"
intr=Interpreter(model_path=m)
intr.allocate_tensor()
inp=intr.get_input_details()[0]
out=intr.get_output_details()[0]
print("OK loaded")
print("Input:", inp["shape"], inp["dtype"], inp["quantization"])
print("Output:", out["shape"], out["dtype"], out["quantization"])
PY
```

The results will look something like this:

```sh
OK loaded
Input: [ 1 640 640 3] <class 'numpy.int8'> (0.003921568859368563, -128)
Output: [ 1 56 8400] <class 'numpy.int8'> (2.914354085922241, -112)
```