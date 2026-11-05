# Drone Detection and Kalman-Filter Tracking

**Assignment:** Drone Detection and Kalman-Filter Tracking (DUT Anti-UAV)  
**Submission date:** November 5, 2026

## Project overview

This project detects and tracks a small drone in video using a fine-tuned YOLO11 object detector and a Kalman filter. YOLO looks at each frame and proposes drone bounding boxes. The Kalman filter uses the drone's previous position and estimated velocity to predict where it should appear next, making tracking more stable when detections are noisy or temporarily missing.

The main goals are to:

1. Fine-tune a pretrained YOLO11 nano (`yolo11n.pt`) model to detect drones in the DUT Anti-UAV dataset.
2. Measure the detector's accuracy on the separate detection test split.
3. Build a single-drone tracker using a constant-velocity Kalman filter, detection gating, short-term coasting, and reacquisition after losing the track.
4. Compare tracking against YOLO alone on 20 video sequences, and investigate the effects of Kalman filter noise and reacquisition settings.

## Requirements

- **Recommended:** Google Colab with a GPU runtime and an internet connection for dataset/model downloads.
- **Python:** A recent Python 3 environment with PyTorch.
- **Main packages:** `ultralytics`, `filterpy`, `datasets`, `numpy`, `matplotlib`, `opencv-python`, and `Pillow`.

The notebook installs its three main additional packages in the initial setup cell:

```python
%pip install -q ultralytics filterpy datasets
```

## How to run the code and notebook

1. Open `Anti-UAV-Visual-Tracking-System.ipynb` in **Google Colab** (or Jupyter with the required dependencies installed).
2. In Colab, select **Runtime > Change runtime type > GPU** if a GPU is available.
4. Select **Runtime > Run all**, or execute the cells **from top to bottom**. The notebook installs dependencies, downloads the DUT Anti-UAV dataset from Hugging Face, prepares the data, trains the detector, caches detections, runs the tracker, and produces the evaluation results.
5. Review the printed metrics, plots, and saved tracking video. For the rendered video, change `VIDEO_NAME` in its cell if you want to inspect a different sequence.
