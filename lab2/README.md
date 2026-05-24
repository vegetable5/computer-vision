# KPI Campus Building Counter

Detects and counts buildings on a satellite image of KPI's main campus using classical Computer Vision methods.

## Usage

```bash
pip install -r requirements.txt
python building_counter_kpi.py
```

Place `KPI_campus.png` in the same directory before running.

## How it works

1. **Bilateral filter** — reduces noise while preserving building edges
2. **Grayscale + CLAHE** — enhances rooftop contrast
3. **Canny edge detection** — vectorizes building outlines
4. **Morphological close** — connects gaps in contours
5. **Contour filtering** — filters by area, solidity and aspect ratio to separate buildings from roads and trees

## Output

- `KPI_result.jpg` — original image with detected buildings outlined in green and numbered
- Terminal: total building count
