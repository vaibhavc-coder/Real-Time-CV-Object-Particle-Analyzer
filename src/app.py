import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from watershed_pipeline import measure_particles, run_watershed

st.set_page_config(
    page_title="Particle Size Analyzer",
    page_icon=":material/insights:",
    layout="wide",
)


@st.cache_resource
def get_yolo():
    from ultralytics import YOLO

    return YOLO("yolov8n-seg.pt")


st.title("Particle Size Analyzer")
st.write("Upload an image or video to segment particles, measure sizes, and export results.")

# Sidebar controls
st.sidebar.header("Settings")
source = st.sidebar.radio("Input", ["Upload Image/Video", "Sample Coins"])
method = st.sidebar.selectbox("Method", ["Watershed (OpenCV)", "YOLOv8-seg"])

if method == "Watershed (OpenCV)":
    use_otsu = st.sidebar.checkbox("Auto Threshold (Otsu)", value=True)
    thresh_val = 100 if use_otsu else st.sidebar.slider("Threshold", 0, 255, 100)
    invert = st.sidebar.checkbox("Invert (dark particles on light bg)", value=False)
    dist_thresh = st.sidebar.slider("Distance Threshold", 1, 50, 15)
else:
    conf = st.sidebar.slider("Confidence", 0.1, 0.9, 0.25, 0.05)

min_area = st.sidebar.slider("Min Area (px)", 10, 500, 50, 10)

st.sidebar.header("Calibration")
calibrated = st.sidebar.checkbox("Convert pixels to microns")
scale = st.sidebar.number_input("Microns per pixel", 0.01, 1000.0, 2.5, 0.1) if calibrated else None

# Load image
img = None
if source == "Sample Coins":
    if Path("data/coins_example.jpg").exists():
        img = cv.imread("data/coins_example.jpg")
    else:
        st.warning("data/coins_example.jpg not found. Please upload an image.")
else:
    uploaded_file = st.file_uploader("Upload an image or video", type=["jpeg", "png", "jpg", "webp", "mp4"])
    if uploaded_file is not None:
        if uploaded_file.name.lower().endswith(".mp4"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name
            cap = cv.VideoCapture(tmp_path)
            total = max(int(cap.get(cv.CAP_PROP_FRAME_COUNT)), 1)
            frame_no = st.sidebar.slider("Frame", 0, total - 1, 0)
            cap.set(cv.CAP_PROP_POS_FRAMES, frame_no)
            ok, img = cap.read()
            cap.release()
            Path(tmp_path).unlink(missing_ok=True)
        else:
            file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
            img = cv.imdecode(file_bytes, cv.IMREAD_COLOR)

if img is None:
    st.info("Upload a file or select 'Sample Coins' in the sidebar to begin.")
    st.stop()

img = cv.resize(img, (500, 500))

# Run segmentation
if method == "Watershed (OpenCV)":
    labels, overlay, distTrans, distThresh = run_watershed(
        img, thresh_val=thresh_val, use_otsu=use_otsu, invert=invert, dist_thresh=dist_thresh
    )
    df = measure_particles(labels, min_area=min_area, microns_per_px=scale)
else:
    model = get_yolo()
    results = model(source=img, conf=conf, verbose=False)
    overlay = results[0].plot()
    rows = []
    if results[0].masks is not None:
        masks = results[0].masks.data.cpu().numpy().astype(np.uint8)
        for i, mask in enumerate(masks, start=1):
            mask = cv.resize(mask, (500, 500), interpolation=cv.INTER_NEAREST)
            area = int(np.sum(mask))
            if area < min_area:
                continue
            _, _, w, h = cv.boundingRect(mask)
            diam = 2 * np.sqrt(area / np.pi)
            row = {
                "particle_id": i,
                "area_px": area,
                "equiv_diameter_px": round(float(diam), 2),
                "aspect_ratio": round(float(w / h), 2) if h > 0 else 0.0,
            }
            if scale:
                row["area_um2"] = round(float(area * (scale ** 2)), 2)
                row["equiv_diameter_um"] = round(float(diam * scale), 2)
            rows.append(row)
    df = pd.DataFrame(rows)

# Summary metrics
size_col = "equiv_diameter_um" if scale else "equiv_diameter_px"
unit = "um" if scale else "px"

c1, c2, c3 = st.columns(3)
c1.metric("Particles Found", len(df))
c2.metric(f"Mean Diameter ({unit})", f"{df[size_col].mean():.2f}" if not df.empty else "-")
c3.metric(f"Median D50 ({unit})", f"{df[size_col].median():.2f}" if not df.empty else "-")

# Original vs Segmented
left, right = st.columns(2)
left.subheader("Original")
left.image(img, channels="BGR", width="stretch")
right.subheader("Segmented")
right.image(overlay, channels="BGR", width="stretch")

# Charts + Table + CSV
if df.empty:
    st.warning("No particles detected. Try adjusting the threshold or min area.")
else:
    st.subheader("Size Distribution")
    hist = px.histogram(df, x=size_col, nbins=15, title=f"Diameter Histogram ({unit})")

    sorted_vals = np.sort(df[size_col].to_numpy())
    cum_pct = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals) * 100
    curve = go.Figure(go.Scatter(x=sorted_vals, y=cum_pct, mode="lines+markers"))
    curve.update_layout(title=f"Cumulative Distribution ({unit})", xaxis_title=unit, yaxis_title="%")

    g1, g2 = st.columns(2)
    g1.plotly_chart(hist, width="stretch")
    g2.plotly_chart(curve, width="stretch")

    st.subheader("Measurements")
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button(
        "Download CSV",
        df.to_csv(index=False).encode("utf-8"),
        "particles.csv",
        "text/csv",
    )
