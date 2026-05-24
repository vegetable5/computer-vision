# Lab 4 — Image Comparison (Keypoint Matching)

Compares two satellite/aerial images of the same location from different sources using keypoint detection and feature matching.

## Pipeline
1. Preprocessing: grayscale → bilateral filter → CLAHE → Gaussian blur
2. Harris Corner Detector
3. SIFT descriptors on Harris keypoints
4. SIFT FLANN feature matching + RANSAC homography filtering
5. Identification probability: `P = RANSAC inliers / Lowe candidates`

## Usage
Place two images in the project folder, update `FILE_1` and `FILE_2` in the script, then run:
```
python image_comparison_lr4.py
```

## Requirements
```
pip install -r requirements.txt
```
