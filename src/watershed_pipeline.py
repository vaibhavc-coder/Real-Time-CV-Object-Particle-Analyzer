import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run_watershed(img, thresh_val=100, use_otsu=False, invert=False, dist_thresh=15):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)

    mode = cv.THRESH_BINARY_INV if invert else cv.THRESH_BINARY
    if use_otsu:
        _, thres = cv.threshold(blur, 0, 255, mode + cv.THRESH_OTSU)
    else:
        _, thres = cv.threshold(blur, thresh_val, 255, mode)

    kernel = np.ones((3, 3), np.uint8)
    clean = cv.morphologyEx(thres, cv.MORPH_OPEN, kernel)
    dilated = cv.morphologyEx(clean, cv.MORPH_DILATE, kernel)

    # 1. Distance Transform
    distTrans = cv.distanceTransform(dilated, cv.DIST_L2, 5)

    # 2. Thresholding and Identifying Components
    _, distThresh = cv.threshold(distTrans, dist_thresh, 255, cv.THRESH_BINARY)
    distThresh = np.uint8(distThresh)
    _, labels = cv.connectedComponents(distThresh)

    # 3. Watershedding
    labels = np.int32(labels)
    labels = cv.watershed(img.copy(), labels)
    overlay = img.copy()
    overlay[labels == -1] = [0, 0, 255]

    return labels, overlay, distTrans, distThresh


def measure_particles(labels, min_area=50, microns_per_px=None):
    rows = []
    for label_id in np.unique(labels):
        if label_id <= 0:
            continue
        mask = (labels == label_id).astype(np.uint8)
        area = int(np.sum(mask))
        if area < min_area:
            continue
        _, _, w, h = cv.boundingRect(mask)
        diam = 2 * np.sqrt(area / np.pi)
        row = {
            "particle_id": int(label_id),
            "area_px": area,
            "equiv_diameter_px": round(float(diam), 2),
            "aspect_ratio": round(float(w / h), 2) if h > 0 else 0.0,
        }
        if microns_per_px:
            row["area_um2"] = round(float(area * (microns_per_px ** 2)), 2)
            row["equiv_diameter_um"] = round(float(diam * microns_per_px), 2)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    prototype = cv.imread("data/coins_example.jpg")
    prototype = cv.resize(prototype, (500, 500))

    labels, overlay, distTrans, distThresh = run_watershed(prototype)
    df = measure_particles(labels)
    print(df.to_string(index=False))

    fig, axes = plt.subplots(3, 1, figsize=(10, 12))
    axes[0].imshow(distTrans, cmap="jet")
    axes[0].set_title("Distance Transform")
    axes[1].imshow(labels, cmap="nipy_spectral")
    axes[1].set_title("Connected Components (Markers)")
    axes[2].imshow(cv.cvtColor(overlay, cv.COLOR_BGR2RGB))
    axes[2].set_title("Watershed Boundaries")

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig("outputs/week2_watershed.png", dpi=150)
