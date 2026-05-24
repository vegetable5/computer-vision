import cv2
import numpy as np
from matplotlib import pyplot as plt
import sys
import os

FILE_1      = "img1.png"
FILE_2      = "img2.png"
RESULT_FILE = "LR5_result.jpg"

BILATERAL_D, BILATERAL_SIGMA           = 9, 75
CLAHE_CLIP, CLAHE_GRID                 = 3.0, (8, 8)
GAUSS_KSIZE                            = (5, 5)
SIFT_CONTRAST_THRESH, SIFT_EDGE_THRESH = 0.08, 15
HARRIS_BLOCK, HARRIS_KSIZE, HARRIS_K, HARRIS_THRESH = 2, 3, 0.04, 0.01
KMEANS_K, KMEANS_ATTEMPTS              = 5, 10
KMEANS_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)


def prepare(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bil  = cv2.bilateralFilter(gray, BILATERAL_D, BILATERAL_SIGMA, BILATERAL_SIGMA)
    return cv2.GaussianBlur(
        cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID).apply(bil),
        GAUSS_KSIZE, 0)


def harris_and_sift(img, prepared):
    dst  = cv2.dilate(cv2.cornerHarris(np.float32(prepared), HARRIS_BLOCK, HARRIS_KSIZE, HARRIS_K), None)
    mask = dst > HARRIS_THRESH * dst.max()
    h    = img.copy()
    h[mask] = [0, 0, 255]
    kp   = [cv2.KeyPoint(float(x[1]), float(x[0]), 13) for x in np.argwhere(mask)]
    sift = cv2.SIFT_create(contrastThreshold=SIFT_CONTRAST_THRESH, edgeThreshold=SIFT_EDGE_THRESH)
    sift.compute(h, kp)
    return h, int(np.sum(mask)), cv2.drawKeypoints(h.copy(), kp, None), kp


def match_images(img1, kp1, img2, kp2, des1, des2, ratio, ransac_thresh=5.0):
    matches = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50)).knnMatch(des1, des2, k=2)
    good    = [m for m, n in matches if m.distance < ratio * n.distance]
    n_cand  = len(good)
    if len(good) >= 4:
        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, mh = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
        if mh is not None:
            good = [m for m, s in zip(good, mh.ravel()) if s]
    result = cv2.drawMatches(img1, kp1, img2, kp2, good, None,
                             matchColor=(0, 255, 0),
                             flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return result, len(good), n_cand, round(len(good) / n_cand, 4) if n_cand > 0 else 0.0


def compare_images(img1, img2, prep1, prep2):
    h  = min(prep1.shape[0], prep2.shape[0])
    w  = min(prep1.shape[1], prep2.shape[1])
    p1, p2 = cv2.resize(prep1, (w, h)), cv2.resize(prep2, (w, h))
    i1, i2 = cv2.resize(img1,  (w, h)), cv2.resize(img2,  (w, h))
    sift      = cv2.SIFT_create(contrastThreshold=SIFT_CONTRAST_THRESH, edgeThreshold=SIFT_EDGE_THRESH)
    kp1, des1 = sift.detectAndCompute(p1, None)
    kp2, des2 = sift.detectAndCompute(p2, None)
    base = match_images(i1, kp1, i2, kp2, des1, des2, ratio=0.7, ransac_thresh=3.0)
    impr = match_images(i1, kp1, i2, kp2, des1, des2, ratio=0.7, ransac_thresh=5.0)
    print(f"Possible matches: {base[2]}")
    print(f"Good matches (baseline): {base[1]}   P = {base[3]:.4f}")
    print(f"Good matches (improved): {impr[1]}   P = {impr[3]:.4f}")
    return i1, i2, p1, p2, base, impr


def segment_kmeans(img, k=KMEANS_K):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    _, label, center = cv2.kmeans(
        rgb.reshape((-1, 3)).astype(np.float32),
        k, None, KMEANS_CRITERIA, KMEANS_ATTEMPTS, cv2.KMEANS_PP_CENTERS)
    return cv2.cvtColor(np.uint8(center)[label.flatten()].reshape(rgb.shape), cv2.COLOR_RGB2BGR)


def segment_otsu(img):
    gray       = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh  = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel     = np.ones((2, 2), np.uint8)
    sure_bg    = cv2.dilate(cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2),
                            kernel, iterations=3)
    dist       = cv2.distanceTransform(sure_bg, cv2.DIST_L2, 3)
    _, sure_fg = cv2.threshold(dist, 0.1 * dist.max(), 255, 0)
    sure_fg    = np.uint8(sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers    = markers + 1
    markers[cv2.subtract(sure_bg, sure_fg) == 255] = 0
    result     = img.copy()
    result[cv2.watershed(result, markers) == -1] = [0, 0, 255]
    return result


def segment_robert(img):
    kv   = np.array([[1, 0], [0, -1]], dtype=np.float64)
    kh   = np.array([[0, 1], [-1, 0]], dtype=np.float64)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    f    = np.fft.fft2(gray)
    vert  = np.abs(np.real(np.fft.ifft2(f * np.fft.fft2(kv, s=gray.shape))))
    horiz = np.abs(np.real(np.fft.ifft2(f * np.fft.fft2(kh, s=gray.shape))))
    return np.clip(np.sqrt(vert**2 + horiz**2) * 255.0, 0, 255).astype(np.uint8)


def visualize(i1, i2, h1, n_h1, sh1, h2, n_h2, sh2,
              base, impr, km1, km2, otsu1, otsu2, rob1, rob2):
    def rgb(x): return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)

    fig   = plt.figure(figsize=(22, 18))
    specs = fig.add_gridspec(4, 4, hspace=0.38, wspace=0.06,
                             top=0.93, bottom=0.02, left=0.01, right=0.99)
    fig.suptitle("Lab 5 — Clustering & Segmentation | RS imagery", fontsize=12)
    fig.subplots_adjust(top=0.93, bottom=0.02, left=0.01, right=0.99)

    def show(ax, img, title, cmap=None):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    panels = [
        (rgb(i1),    f"1. Image 1 (original)"),
        (rgb(i2),    f"2. Image 2 (original)"),
        (rgb(h1),    f"3. Harris img1 ({n_h1} corners)"),
        (rgb(h2),    f"4. Harris img2 ({n_h2} corners)"),
        (rgb(km1),   f"5. K-Means img1 (k={KMEANS_K})"),
        (rgb(km2),   f"6. K-Means img2 (k={KMEANS_K})"),
        (rgb(sh1),   f"7. SIFT+Harris img1"),
        (rgb(sh2),   f"8. SIFT+Harris img2"),
        (rgb(otsu1), f"9. OTSU img1"),
        (rgb(otsu2), f"10. OTSU img2"),
        (rob1,       f"11. Roberts img1"),
        (rob2,       f"12. Roberts img2"),
    ]
    for idx, (img, title) in enumerate(panels):
        ax   = fig.add_subplot(specs[idx // 4, idx % 4])
        cmap = "gray" if idx >= 10 else None
        show(ax, img, title, cmap)

    ax_w = fig.add_subplot(specs[3, :])
    show(ax_w, rgb(impr[0]),
         f"13. SIFT FLANN  |  baseline: {base[1]}/{base[2]} P={base[3]:.4f}"
         f"  |  improved: {impr[1]}/{impr[2]} P={impr[3]:.4f}")

    plt.savefig(RESULT_FILE, dpi=120, bbox_inches="tight")
    print(f"Result saved to: {RESULT_FILE}")
    plt.show()


if __name__ == "__main__":
    for f in (FILE_1, FILE_2):
        if not os.path.exists(f):
            print(f"File not found: {f}")
            sys.exit(1)

    img1, img2 = cv2.imread(FILE_1), cv2.imread(FILE_2)
    if img1 is None or img2 is None:
        print("Could not read images")
        sys.exit(1)

    print(f"Image 1: {FILE_1}  {img1.shape[1]}x{img1.shape[0]} px")
    print(f"Image 2: {FILE_2}  {img2.shape[1]}x{img2.shape[0]} px")

    i1, i2, p1, p2, base, impr = compare_images(img1, img2, prepare(img1), prepare(img2))
    h1, n_h1, sh1, _ = harris_and_sift(i1, p1)
    h2, n_h2, sh2, _ = harris_and_sift(i2, p2)
    print(f"Harris | img1: {n_h1} corners  img2: {n_h2} corners")

    km1,   km2   = segment_kmeans(i1),  segment_kmeans(i2)
    otsu1, otsu2 = segment_otsu(i1),    segment_otsu(i2)
    rob1,  rob2  = segment_robert(i1),  segment_robert(i2)

    for name, arr in [("LR5_kmeans_1", km1), ("LR5_kmeans_2", km2),
                      ("LR5_otsu_1",   otsu1), ("LR5_otsu_2", otsu2),
                      ("LR5_robert_1", rob1),  ("LR5_robert_2", rob2)]:
        cv2.imwrite(f"{name}.jpg", arr)

    visualize(i1, i2, h1, n_h1, sh1, h2, n_h2, sh2,
              base, impr, km1, km2, otsu1, otsu2, rob1, rob2)