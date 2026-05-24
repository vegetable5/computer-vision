# Person Detector — Lab Work #6

Person detection in a video stream using MobileNet SSD via OpenCV DNN module.

## Requirements

```
pip install -r requirements.txt
```

## Files

| File | Description |
|------|-------------|
| `Person_detector.py` | Main script |
| `MobileNetSSD_deploy.prototxt.txt` | Network architecture |
| `MobileNetSSD_deploy.caffemodel` | Pre-trained weights |
| `Video_0.mp4` | Test video |

## Usage

Place all files in the same directory and run:

```
python Person_detector.py
```

To use a webcam instead of a video file, set `VIDEO = 0` in the config section.  
Press `q` or `Esc` to exit.
