# 04 : INT8 Quantization

## 1. Prepare the folder and check the files contained 

In WSL (located in the project folder containing the models):

```sh
ls -lh
# You should see: yolo11m-pose.onnx, yolo11m_pose_savedmodel/, yolo11m-pose.tflite (float32)
```

---

## 2. Creating a "representative dataset" for INT8

This is the heart of Edge TPU INT8 quantization: You need realistic input samples (images/frames) to calibrate the scale/zero-point.
The simplest approach: Use 50–300 sample images (from your actual videos).

### Create a folder: calib_images/

- If you already have images, place them in `calib_images/`
- If you only have video, crop the frames first.

Example of cropping frames from a video (select 1 sample file):

```sh
mkdir -p calib_images
# Change the video path to match yours
ffmpeg -i videos/original/sample.mp4 -vf "fps=2" -vframes 200 calib_images/frame_%04d.jpg
```

> If WSL doesn't have ffmpeg: `sudo apt -y install ffmpeg`

### If you don't have any images or videos yet, For serious Edge TPU implementation:

You should have real-world images that closely resemble the data the model will encounter in real life. Representative datasets are responsible for:
- Calculating scale/zero-point
- Adjusting the dynamic range of activation
- Reducing accuracy drop during INT8 transformation

> Without real-world data, quantization will be inaccurate, and accuracy may drop sharply.

**The correct solution (recommended), even without a dataset for behavior detection, is to use:**
- Images of ordinary people
- Images from the COCO dataset
- Or even random pose images from the internet

**Appropriate quantity:**
- A minimum of 50 images
- 100–300 images (ideal)

### Download 200 COCO sample images

There are two options (you can run either):
- Fast/Lightweight (recommended): Use coco128 (small, fast download) and “copy/randomly select” 200 images.
- True COCO (very heavy): Download val2017 (large file ~1GB+) and randomly select 200 images.

**Fast/Lightweight (recommended) — Use coco128 and complete the 200 images.**

Run in WSL in the project folder to create the file. `make_calib_from_coco128.sh`

```sh
cat > make_calib_from_coco128.sh << 'SH'
#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-calib_images}"
N="${2:-200}"

mkdir -p "$OUT_DIR"
TMP_DIR=".tmp_coco128"
rm -rf "$TMP_DIR"
mkdir -p "$TMP_DIR"

echo "[1/3] Download coco128 (small sample dataset)..."
# coco128 zip from Ultralytics assets (small)
curl -L -o "$TMP_DIR/coco128.zip" "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"

echo "[2/3] Extract..."
unzip -q "$TMP_DIR/coco128.zip" -d "$TMP_DIR"

# images path inside coco128
IMG_DIR="$TMP_DIR/coco128/images/train2017"
if [ ! -d "$IMG_DIR" ]; then 
echo "ERROR: Expected images at $IMG_DIR but not found." 
exit 1
fi

echo "[3/3] Build representative images: $N files -> $OUT_DIR"
# If coco128 has < N images, we will sample with replacement (copy/rename)
python3 - << PY
import os, random, shutil, glob
out_dir = "${OUT_DIR}"
n = int("${N}")
img_dir = "${IMG_DIR}"

paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
if not paths: 
raise SystemExit(f"No .jpg images found in {img_dir}")

random.seed(42)
for i in range(n): 
src = random.choice(paths) 
dst = os.path.join(out_dir, f"coco128_{i:04d}.jpg") 
shutil.copy2(src, dst)

print(f"Done: {n} images in {out_dir}/")
PY

echo "OK"
echo "Tip: Next step is INT8 convert using these images as representative dataset."
SH

chmod +x make_calib_from_coco128.sh
```

Run script

```sh
./make_calib_from_coco128.sh calib_images 200
ls -1 calib_images | head
```

> `calib_images/` is now available for quantization.

**Real COCO Version (val2017) — Random 200 Images (Large File)**

If you want the "real COCO," use this script instead. (Uses more data and space) Create a file `make_calib_from_coco_val2017.sh`

```sh
cat > make_calib_from_coco_val2017.sh << 'SH'
#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-calib_images}"
N="${2:-200}"

mkdir -p "$OUT_DIR"
TMP_DIR=".tmp_coco_val2017"
rm -rf "$TMP_DIR"
mkdir -p "$TMP_DIR"

echo "[1/3] Download COCO val2017 (large ~1GB+)..."
# Official COCO val2017 images zip
curl -L -o "$TMP_DIR/val2017.zip" "http://images.cocodataset.org/zips/val2017.zip"

echo "[2/3] Extract..."
unzip -q "$TMP_DIR/val2017.zip" -d "$TMP_DIR"

IMG_DIR="$TMP_DIR/val2017"
if [ ! -d "$IMG_DIR" ]; then 
echo "ERROR: Expected images at $IMG_DIR but not found." 
exit 1
fi

echo "[3/3] Random sample: $N -> $OUT_DIR"
python3 - << PY
import os, random, shutil, glob
out_dir = "${OUT_DIR}"
n = int("${N}")
img_dir = "${IMG_DIR}"

paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
if len(paths) < n: 
raise SystemExit(f"Not enough images: {len(paths)} found, need {n}")

random.seed(42)
sample = random.sample(paths, n)
for i, src in enumerate(sample): 
dst = os.path.join(out_dir, f"coco_val2017_{i:04d}.jpg") 
shutil.copy2(src, dst)

print(f"Done: {n} images in {out_dir}/")
PY

echo "OK"
SH

chmod +x make_calib_from_coco_val2017.sh
```

Run `./make_calib_from_coco_val2017.sh calib_images 200

---

## 3. Perform TFLite INT8 (Full Integer Quantization)

We will convert from SavedModel to TFLite INT8 (this method is recommended as it is more stable).

Run the [to_tflite_int8.py](../scripts/to_tflite_int8.py) file using the command `python to_tflite_int8.py`.
Next, check the obtained file using the command `ls -lh yolo11m-pose_int8.tflite`.

