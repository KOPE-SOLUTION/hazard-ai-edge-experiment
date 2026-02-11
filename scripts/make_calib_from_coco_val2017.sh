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
