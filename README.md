# Real-Time CV Object & Particle Size Analyzer

A Computer Vision web app that takes microscope/optical images, detects and separates particles, measures their sizes, and plots live size distribution charts.

## 4-Week Plan
- **Week 1 — OpenCV Basics:** Count separated particles and measure pixel areas using grayscale, thresholding, and contours.
- **Week 2 — Overlapping Particles:** Use YOLOv8-seg / Watershed segmentation to separate touching particles and compute diameter, area, and aspect ratio.
- **Week 3 — Streamlit Dashboard:** Build an interactive web app with image upload, pixel-to-micron calibration, live size distribution (PSD) charts, and CSV export.
- **Week 4 — Polish & Deploy:** Test on diverse sample images, deploy to Streamlit Cloud, and record a 2-minute demo video.

## Structure
- `src/` — Python modules (CV pipeline, size calculations, Streamlit app)
- `data/` — Sample optical/microscope images
- `notebooks/` — Exploration & segmentation experiments
- `outputs/` — Segmented overlays, plots, and CSV reports

## Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Segmentation Comparison (Watershed vs. YOLOv8-seg)
| Aspect | OpenCV Watershed | YOLOv8-seg (`ultralytics`) |
|---|---|---|
| **Training needed?** | No (works out-of-the-box) | Yes, for lab particles (COCO weights only know 80 everyday classes) |
| **Speed (CPU)** | Very fast | Slower (neural network inference) |
| **Overlapping objects** | Good when centers are distinct | Strong when fine-tuned on domain data |
| **Sensitivity** | Sensitive to lighting, contrast, and threshold tuning | Robust to varied backgrounds once fine-tuned |

## Limitations
- Generic pretrained `yolov8n-seg.pt` is trained on COCO (80 everyday classes) and does not natively recognize microscope/lab particles without fine-tuning on a custom particle dataset.
- Classical Watershed segmentation is sensitive to lighting, contrast, and threshold tuning.
- Pixel-to-micron calibration requires a known physical reference scale; uncalibrated runs report pixel dimensions only.
