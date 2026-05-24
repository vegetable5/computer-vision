# KPI Campus Building Counter — Lab 3

Counts buildings in the KPI main campus from a Bing Maps aerial image using classical Computer Vision methods.

## Pipeline

Original → Bilateral filter → CLAHE (Lab) → Gaussian blur → Pillow Sharpen+Detail → Canny edges → Morphological close → Contour detection

## Requirements

```
pip install -r requirements.txt
```

## Usage

Place `KPI_campus.png` in the project folder and run:

```
python building_counter_kpi_lr3.py
```

Results are saved to `KPI_result_lr3.jpg`.
