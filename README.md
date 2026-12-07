# Motion Detection Using Contours

Experiments for detecting and tracking motion by comparing frames and contours.

## Contents

- `main.py` - Detects differences between two images and draws contour boxes.
- `main1.py` - Uses MOG2 and an Euclidean distance tracker across two images.
- `main1video.py` - Processes a video with frame differencing and tracking.
- `tracker.py` - Simple center-point object tracker.
- `test/` - Input videos and extracted image frames.
- `tracked_result.avi` - Example tracked video output.
- `tracked_result_2_images.jpg` - Example tracked image output.

## Setup

```bash
pip install opencv-python numpy matplotlib
```

Run an example from this folder:

```bash
python main.py
# or
python main1.py
python main1video.py
```

The video and image paths are relative to this folder. Press `q` to stop the video viewer or a key to close OpenCV windows.
