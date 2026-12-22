from ultralytics import YOLO
import numpy as np
import pandas as pd
import cv2 as cv

# load the model
model = YOLO('yolov8n-seg.pt')

def make_synthetic_particles(count = 15, radius = 20, img_size = 500):
    img = np.zeros([img_size,img_size,3], dtype='uint8')
    for _ in range(count):
        x_cord = np.random.randint(radius, img_size - radius)
        y_cord = np.random.randint(radius, img_size - radius)
        cv.circle(img, [x_cord,y_cord], radius, [0,255,0], -1)
    return img

def measure_particles(masks, min_area=50):
    rows = []
    id = 0
    for mask in masks:
        area = int(np.sum(mask))
        if area < min_area:
            continue
        _, _, w, h = cv.boundingRect(mask)
        rows.append(
            {
                "particle_id": int(id),
                "area_px": area,
                "equiv_diameter_px": round(float(2 * np.sqrt(area / np.pi)), 2),
                "aspect_ratio": round(float(w / h), 2) if h > 0 else 0.0,
            }
        )
        id += 1
    return pd.DataFrame(rows)

src = "data/coins_example.jpg"
img = cv.imread(src)
if img is None: src = make_synthetic_particles()

results = model(source = src, show = True, conf = 0.1, save = True)

if results[0].masks is not None:
    masks = results[0].masks.data.cpu().numpy().astype(np.uint8)
    df = measure_particles(masks)
    print(df.to_string(index=False))
else:
    print("no data")