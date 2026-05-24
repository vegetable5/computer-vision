import cv2
import numpy as np
from matplotlib import pyplot as plt
import sys
import os

FILE_1      = "img1.png"
FILE_2      = "img2.png"
RESULT_FILE = "LR4_result.jpg"

# Bilateral filter — preserves edges while removing noise
BILATERAL_D     = 9
BILATERAL_SIGMA = 75

# CLAHE — enhances local contrast to make features more distinct
CLAHE_CLIP = 3.0
CLAHE_GRID = (8, 8)

# Gaussian blur — smooths residual noise before keypoint detection
GAUSS_KSIZE = (5, 5)

# SIFT parameters
SIFT_CONTRAST_THRESH = 0.08
SIFT_EDGE_THRESH     = 15

# Harris corner detector parameters
HARRIS_BLOCK  = 2
HARRIS_KSIZE  = 3
HARRIS_K      = 0.04
HARRIS_THRESH = 0.01


def prepare(img):
    gray      = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bilateral = cv2.bilateralFilter(gray, BILATERAL_D, BILATERAL_SIGMA, BILATERAL_SIGMA)
    clahe     = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
    return cv2.GaussianBlur(clahe.apply(bilateral), GAUSS_KSIZE, 0)


def harris_and_sift(img, prepared):
    # Detect Harris corners
    dst  = cv2.cornerHarris(np.float32(prepared), HARRIS_BLOCK, HARRIS_KSIZE, HARRIS_K)
    dst  = cv2.dilate(dst, None)
    mask = dst > HARRIS_THRESH * dst.max()

    # Harris result — corners marked red
    harris_img = img.copy()
    harris_img[mask] = [0, 0, 255]

    # SIFT descriptors on Harris keypoints
    kp   = [cv2.KeyPoint(float(x[1]), float(x[0]), 13) for x in np.argwhere(mask)]
    sift = cv2.SIFT_create(contrastThreshold=SIFT_CONTRAST_THRESH,
                           edgeThreshold=SIFT_EDGE_THRESH)
    sift.compute(harris_img, kp)
    sift_img = cv2.drawKeypoints(harris_img.copy(), kp, None)

    return harris_img, int(np.sum(mask)), sift_img, kp


def match_images(img1, kp1, img2, kp2, des1, des2, ratio, ransac_thresh=5.0):
    flann   = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    matches = flann.knnMatch(des1, des2, k=2)

    # Ratio test as per Lowe's paper
    good = [m for m, n in matches if m.distance < ratio * n.distance]
    n_candidates = len(good)

    # RANSAC homography — removes geometrically inconsistent matches
    if len(good) >= 4:
        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
        if mask is not None:
            good = [m for m, msk in zip(good, mask.ravel()) if msk]

    result = cv2.drawMatches(img1, kp1, img2, kp2, good, None,
                             matchColor=(0, 255, 0),
                             flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    # P = RANSAC inliers / Lowe candidates
    prob = round(len(good) / n_candidates, 4) if n_candidates > 0 else 0.0
    return result, len(good), n_candidates, prob


def compare_images(img1, img2, prep1, prep2):
    # Resize to same size for fair comparison
    h = min(prep1.shape[0], prep2.shape[0])
    w = min(prep1.shape[1], prep2.shape[1])
    p1 = cv2.resize(prep1, (w, h))
    p2 = cv2.resize(prep2, (w, h))
    i1 = cv2.resize(img1,  (w, h))
    i2 = cv2.resize(img2,  (w, h))

    sift = cv2.SIFT_create(contrastThreshold=SIFT_CONTRAST_THRESH,
                           edgeThreshold=SIFT_EDGE_THRESH)
    kp1, des1 = sift.detectAndCompute(p1, None)
    kp2, des2 = sift.detectAndCompute(p2, None)

    base = match_images(i1, kp1, i2, kp2, des1, des2, ratio=0.7, ransac_thresh=3.0)
    impr = match_images(i1, kp1, i2, kp2, des1, des2, ratio=0.7, ransac_thresh=5.0)

    print(f"Possible matches: {base[2]}")
    print(f"Good matches (baseline): {base[1]}   P = {base[3]:.4f}")
    print(f"Good matches (improved): {impr[1]}   P = {impr[3]:.4f}")

    return i1, i2, p1, p2, base, impr


def visualize(i1, i2, h1, n_h1, sh1, h2, n_h2, sh2, base, impr):
    fig, axes = plt.subplots(2, 4, figsize=(20, 8),
                             gridspec_kw={"hspace": 0.25, "wspace": 0.05})
    fig.suptitle("Image comparison pipeline — Lab 4 (keypoint matching)", fontsize=13)
    fig.subplots_adjust(top=0.93, bottom=0.02, left=0.01, right=0.99)

    def show(ax, image, title, cmap=None):
        ax.imshow(image, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    show(axes[0, 0], cv2.cvtColor(i1,  cv2.COLOR_BGR2RGB), "1. Image 1 (original)")
    show(axes[0, 1], cv2.cvtColor(i2,  cv2.COLOR_BGR2RGB), "2. Image 2 (original)")
    show(axes[0, 2], cv2.cvtColor(h1,  cv2.COLOR_BGR2RGB), f"3. Harris img1 ({n_h1} corners)")
    show(axes[0, 3], cv2.cvtColor(h2,  cv2.COLOR_BGR2RGB), f"4. Harris img2 ({n_h2} corners)")
    show(axes[1, 0], cv2.cvtColor(sh1, cv2.COLOR_BGR2RGB), f"5. SIFT+Harris img1")
    show(axes[1, 1], cv2.cvtColor(sh2, cv2.COLOR_BGR2RGB), f"6. SIFT+Harris img2")

    for ax in axes[1, 2:]:
        ax.remove()
    gs     = axes[1, 0].get_gridspec()
    ax_b   = fig.add_subplot(gs[1, 2:])
    show(ax_b, cv2.cvtColor(impr[0], cv2.COLOR_BGR2RGB),
         f"7. SIFT FLANN — baseline: {base[1]}/{base[2]} P={base[3]:.4f} | "
         f"improved: {impr[1]}/{impr[2]} P={impr[3]:.4f}")

    plt.show()


if __name__ == "__main__":
    for f in (FILE_1, FILE_2):
        if not os.path.exists(f):
            print(f"File not found: {f}")
            sys.exit(1)

    img1 = cv2.imread(FILE_1)
    img2 = cv2.imread(FILE_2)
    if img1 is None or img2 is None:
        print("Could not read images")
        sys.exit(1)

    print(f"Image 1: {FILE_1}  {img1.shape[1]}x{img1.shape[0]} px")
    print(f"Image 2: {FILE_2}  {img2.shape[1]}x{img2.shape[0]} px")

    prep1, prep2               = prepare(img1), prepare(img2)
    i1, i2, p1, p2, base, impr = compare_images(img1, img2, prep1, prep2)
    h1, n_h1, sh1, kp1        = harris_and_sift(i1, p1)
    h2, n_h2, sh2, kp2        = harris_and_sift(i2, p2)
    print(f"Harris | img1: {n_h1} corners  img2: {n_h2} corners")
    print(f"SIFT+Harris | img1: {len(kp1)} kp  img2: {len(kp2)} kp")

    cv2.imwrite(RESULT_FILE, impr[0])
    print(f"Result saved to: {RESULT_FILE}")

    visualize(i1, i2, h1, n_h1, sh1, h2, n_h2, sh2, base, impr)