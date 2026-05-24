import cv2
import numpy as np
from matplotlib import pyplot as plt
import sys
import os

FILE_IN  = "KPI_campus.png"
FILE_OUT = "KPI_result.jpg"

# Bilateral filter — preserves edges while removing noise
BILATERAL_D      = 20
BILATERAL_SIGMA  = 40

# CLAHE — enhances local contrast to make rooftops more distinct
CLAHE_CLIP = 2.5
CLAHE_GRID = (8, 8)

# Canny thresholds — tuned for aerial imagery
CANNY_LOW  = 80
CANNY_HIGH = 150

# Smaller kernel avoids over-filling the morphological close result
MORPH_KSIZE = (3, 3)

# Contour filters — separates buildings from roads, trees and noise
MIN_AREA         = 1500
MAX_AREA         = 25000
MIN_SOLIDITY     = 0.60   # roads and tree clusters have irregular shapes (low solidity)
MAX_ASPECT_RATIO = 4.0    # excludes elongated objects like roads and fences
MIN_DIM          = 40     # minimum bounding box side (filters out small ground patches)


def prepare(img):
    # Step 1: reduce noise while keeping building edges sharp
    bilateral = cv2.bilateralFilter(img, BILATERAL_D, BILATERAL_SIGMA, BILATERAL_SIGMA)
    # Step 2: convert to grayscale
    gray      = cv2.cvtColor(bilateral, cv2.COLOR_BGR2GRAY)
    # Step 3: enhance contrast so rooftops stand out from surroundings
    clahe     = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
    enhanced  = clahe.apply(gray)
    # Step 4: detect edges with L2 gradient for higher accuracy
    edges     = cv2.Canny(enhanced, CANNY_LOW, CANNY_HIGH, L2gradient=True)
    # Step 5: close small gaps in contours so building outlines are complete
    kernel    = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KSIZE)
    closed    = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    return gray, enhanced, edges, closed


def detect(img, closed):
    # RETR_LIST retrieves all contours without hierarchy — consistent across OpenCV versions
    cnts, _ = cv2.findContours(closed.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    result = img.copy()
    total  = 0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < MIN_AREA or area > MAX_AREA:
            continue
        # Skip elongated shapes (roads, fences)
        x, y, w, h = cv2.boundingRect(c)
        if max(w, h) / min(w, h) > MAX_ASPECT_RATIO:
            continue
        # Skip small ground patches
        if min(w, h) < MIN_DIM:
            continue
        # Skip irregular shapes (trees, road intersections)
        hull_area = cv2.contourArea(cv2.convexHull(c))
        if hull_area == 0 or (area / hull_area) < MIN_SOLIDITY:
            continue
        cv2.drawContours(result, [c], -1, (0, 255, 0), 2)
        M = cv2.moments(c)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.putText(result, str(total + 1), (cx - 10, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        total += 1
    return result, total


def visualize(img, gray, enhanced, edges, closed, result, total):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Image processing pipeline — KPI campus (Bing Maps)", fontsize=14)

    stages = [
        (cv2.cvtColor(img, cv2.COLOR_BGR2RGB),    "1. Original",            None),
        (gray,                                     "2. Bilateral + Gray",    "gray"),
        (enhanced,                                 "3. CLAHE",               "gray"),
        (edges,                                    "4. Canny edges",         "gray"),
        (closed,                                   "5. Morphological close", "gray"),
        (cv2.cvtColor(result, cv2.COLOR_BGR2RGB), f"6. Result: {total} buildings", None),
    ]

    for ax, (image, title, cmap) in zip(axes.flat, stages):
        ax.imshow(image, cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    if not os.path.exists(FILE_IN):
        print(f"File not found: {FILE_IN}")
        sys.exit(1)

    img = cv2.imread(FILE_IN)
    if img is None:
        print(f"Could not read: {FILE_IN}")
        sys.exit(1)

    gray, enhanced, edges, closed = prepare(img)
    result, total = detect(img, closed)

    cv2.imwrite(FILE_OUT, result)
    visualize(img, gray, enhanced, edges, closed, result, total)

    print(f"Buildings detected: {total}")
    print(f"Result saved to:    {FILE_OUT}")