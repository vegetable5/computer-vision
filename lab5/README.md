# Lab 5 — Clustering & Segmentation | Computer Vision

Extension of Lab 4 (Harris + SIFT + FLANN matching) with pixel-level clustering and segmentation methods applied to remote sensing imagery.

## Methods

- **K-Means** — pixel clustering via `cv2.kmeans`, k=5
- **OTSU + Watershed** — threshold segmentation with boundary detection
- **Roberts cross** — edge detection via `numpy.fft`, no scipy required

## Usage

Place `img1.png` and `img2.png` in the project folder and run:

```
python image_clustering_lr5.py
```

## Output

| File | Description |
|------|-------------|
| `LR5_result.jpg` | Full pipeline visualization (13 panels) |
| `LR5_kmeans_1/2.jpg` | K-Means segmentation |
| `LR5_otsu_1/2.jpg` | OTSU + Watershed segmentation |
| `LR5_robert_1/2.jpg` | Roberts edge map |

## Requirements

```
opencv-python
numpy
matplotlib
```
