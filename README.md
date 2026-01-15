# TensorFlow Nightly Environment Setup

This project uses **TensorFlow Nightly**, **OpenCV**, and **NumPy**.
Follow the instructions below to create a clean environment and install
all dependencies correctly.

------------------------------------------------------------------------

## 1. Install Python 3.10

TensorFlow Nightly requires **Python 3.10 or 3.11**.\
Download Python 3.10 from: https://www.python.org/downloads/

------------------------------------------------------------------------

## 2. Create a virtual environment

### Windows

``` bash
python -m venv tf_env
tf_env\Scriptsctivate
```

### Linux/macOS

``` bash
python -m venv tf_env
source tf_env/bin/activate
```

------------------------------------------------------------------------

## 3. Upgrade pip

``` bash
pip install --upgrade pip
```

------------------------------------------------------------------------

## 4. Install dependencies

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

## 5. Verify installation

``` python
import tensorflow as tf
import cv2
import numpy as np

print("TensorFlow:", tf.__version__)
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))
```

------------------------------------------------------------------------

## 6. Run the program

``` bash
python crowd_emo_detector.py
```

