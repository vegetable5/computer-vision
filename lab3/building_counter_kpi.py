import cv2
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image, ImageEnhance
from PIL.ImageFilter import DETAIL
import sys
import os

FILE_IN  = "KPI_campus.png"
FILE_OUT = "KPI_result_lr3.jpg"

# Bilateral filter — preserves edges while removing noise
BILATERAL_D     = 20
BILATERAL_SIGMA = 40

# CLAHE via Lab color space — boosts local contrast without color distortion
CLAHE_CLIP = 2.5
CLAHE_GRID = (8, 8)

# Gaussian blur — final noise reduction before sharpening
GAUSS_KSIZE = (3, 3)

# Pillow sharpening — accentuates rooftop edges before Canny
SHARPEN_FACTOR = 2.0

# Canny thresholds
CANNY_LOW  = 80
CANNY_HIGH = 150

# Morphological close kernel
MORPH_KSIZE = (3, 3)

# Contour filters — separates buildings from roads, trees and noise
MIN_AREA         = 1000
MAX_AREA         = 25000
MIN_SOLIDITY     = 0.57
MAX_ASPECT_RATIO = 4.0
MIN_DIM          = 35


def prepare(img):
    W, H = img.shape[1], img.shape[0]

    # Step 1: bilateral filter on color image — keeps building edges sharp
    bilateral = cv2.bilateralFilter(img, BILATERAL_D, BILATERAL_SIGMA, BILATERAL_SIGMA)

    # Step 2: CLAHE applied only to the L channel in Lab space
    lab = cv2.cvtColor(bilateral, cv2.COLOR_BGR2Lab)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
    enhanced_bgr = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_Lab2BGR)
    gray = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2GRAY)

    # Step 3: Gaussian blur — smooths residual noise
    blurred = cv2.GaussianBlur(gray, GAUSS_KSIZE, 0)

    # Step 4: Pillow SHARPEN + DETAIL — sharpens rooftop edges before Canny
    pil = Image.fromarray(blurred)
    sharp = np.array(ImageEnhance.Sharpness(pil).enhance(SHARPEN_FACTOR).filter(DETAIL))

    # Step 5: Canny edge detection
    edges = cv2.Canny(sharp, CANNY_LOW, CANNY_HIGH, L2gradient=True)

    # Step 6: morphological close — fills small gaps in building outlines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KSIZE)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    return bilateral, enhanced_bgr, sharp, edges, closed


def detect(img, closed):
    cnts, _ = cv2.findContours(closed.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    result  = img.copy()
    total   = 0

    for c in cnts:
        area = cv2.contourArea(c)
        if area < MIN_AREA or area > MAX_AREA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if max(w, h) / max(min(w, h), 1) > MAX_ASPECT_RATIO:
            continue
        if min(w, h) < MIN_DIM:
            continue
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


def visualize(img, bilateral, enhanced, sharp, edges, closed, result, total):
    fig, axes = plt.subplots(2, 4, figsize=(22, 10))
    fig.suptitle("Image processing pipeline — KPI campus (Bing Maps) — Lab 3", fontsize=13)

    stages = [
        (cv2.cvtColor(img,       cv2.COLOR_BGR2RGB), "1. Original",              None),
        (cv2.cvtColor(bilateral, cv2.COLOR_BGR2RGB), "2. Bilateral filter",      None),
        (cv2.cvtColor(enhanced,  cv2.COLOR_BGR2RGB), "3. CLAHE (Lab)",           None),
        (sharp,                                       "4. Gaussian + Sharpen",   "gray"),
        (edges,                                       "5. Canny edges",          "gray"),
        (closed,                                      "6. Morphological close",  "gray"),
        (cv2.cvtColor(result,    cv2.COLOR_BGR2RGB), f"7. Result: {total} buildings", None),
    ]

    for ax, (image, title, cmap) in zip(axes.flat, stages):
        ax.imshow(image, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    axes.flat[-1].axis("off")  # hide the 8th empty panel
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

    bilateral, enhanced, sharp, edges, closed = prepare(img)
    result, total = detect(img, closed)

    cv2.imwrite(FILE_OUT, result)
    visualize(img, bilateral, enhanced, sharp, edges, closed, result, total)

    print(f"Buildings detected: {total}")
    print(f"Result saved to:    {FILE_OUT}")