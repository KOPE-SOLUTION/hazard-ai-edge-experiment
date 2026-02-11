# 01 : WSL Setup

## 1. Install WSL2 + Ubuntu (if you don't already have it).

Open PowerShell (Admin) and run: `wsl --install -d Ubuntu`. Then restart and open Ubuntu (WSL).

---

## 2. Update + Install Python/Tools

On Ubuntu (WSL), run:

```sh
sudo apt update && sudo apt -y upgrade
sudo apt -y install python3 python3-venv python3-pip git
```

---

## 3. Import your project into WSL.

The zip file is on the Windows side; we recommend placing it in `C:\work\...` and accessing it from WSL via `/mnt/c/...`

Example:

```sh
cd /mnt/c/work
ls
```

<br>

Unzip:

```sh
unzip real-time-hazardous-behavior-detection-main.zip
cd real-time-hazardous-behavior-detection-main
```

Place the `yolo11m-pose.pt` model file in this folder (or correct the path in the export command).

---

## 4. Create a Virtualenv for "model transformation".

```sh
python3 -m venv .venv-export
source .venv-export/bin/activate
python -m pip install --upgrade pip wheel setuptools
```

<br>

**Install the required packages (ONNX cable + TFLite).**

```sh
pip install ultralytics onnx onnxsim onnxruntime
pip install tensorflow
```