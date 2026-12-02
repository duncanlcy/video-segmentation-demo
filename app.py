"""Streamlit demo of the grey-mask video segmentation and YOLO check.

Run from this folder:

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.segment import (  # noqa: E402
    DEFAULT_LOWER,
    DEFAULT_UPPER,
    EXCLUDED_CLASS_ID,
    bgr_to_rgb,
    grey_segment,
)

SAMPLES = ROOT / "samples"


@st.cache_resource
def load_model():
    from ultralytics import YOLO

    return YOLO("yolo11n.pt")


CLIPS = {
    "People intersection": SAMPLES / "people_intersection",
    "Car highway": SAMPLES / "car_highway",
}

st.set_page_config(page_title="Grey video segmentation", layout="wide")
st.title("Grey video segmentation")
st.write(
    "The notebook keeps grey pixels with an HSV range, then runs YOLO11n on the "
    "masked video. Saturated color is removed. COCO class 74 (clock) is excluded. "
    "The sample frames below are downscaled excerpts of those saved results, so "
    "some boxes are already drawn on the picture."
)

with st.sidebar:
    st.header("HSV range")
    st.caption("Defaults match the notebook: hue 0–179, saturation 0–45, value 50–200.")
    hue = st.slider("Hue", 0, 179, (DEFAULT_LOWER[0], DEFAULT_UPPER[0]))
    saturation = st.slider("Saturation", 0, 255, (DEFAULT_LOWER[1], DEFAULT_UPPER[1]))
    value = st.slider("Value", 0, 255, (DEFAULT_LOWER[2], DEFAULT_UPPER[2]))

clip_name = st.selectbox("Sample clip", list(CLIPS))
frame_paths = sorted(CLIPS[clip_name].glob("*.jpg"))
frame_index = st.slider("Sample frame", 0, len(frame_paths) - 1, 0)
upload = st.file_uploader("Or upload your own frame", type=["jpg", "jpeg", "png", "bmp"])

if upload is not None:
    encoded = np.frombuffer(upload.getvalue(), dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    frame_label = upload.name
else:
    frame = cv2.imread(str(frame_paths[frame_index]))
    frame_label = frame_paths[frame_index].name

if frame is None:
    st.error("Could not read that image.")
    st.stop()

lower = (hue[0], saturation[0], value[0])
upper = (hue[1], saturation[1], value[1])
mask, segmented = grey_segment(frame, lower, upper)
kept = float((mask > 0).mean())

original_col, mask_col, kept_col = st.columns(3)
original_col.image(bgr_to_rgb(frame), caption=f"Frame · {frame_label}", width="stretch")
mask_col.image(mask, caption="Grey mask", width="stretch", clamp=True)
kept_col.image(bgr_to_rgb(segmented), caption=f"Kept pixels · {kept:.0%} of the frame", width="stretch")

run_yolo = st.button("Run YOLO on the masked frame", type="primary")
if run_yolo:
    with st.spinner("Loading YOLO11n and detecting objects..."):
        model = load_model()
        allowed = [class_id for class_id in range(80) if class_id != EXCLUDED_CLASS_ID]
        result = model.predict(
            segmented,
            conf=0.25,
            iou=0.75,
            classes=allowed,
            verbose=False,
        )[0]
    annotated = result.plot()
    st.image(bgr_to_rgb(annotated), caption="YOLO11n on the masked frame", width="stretch")
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        st.info("No objects passed the 0.25 confidence threshold.")
    else:
        names = result.names
        rows = []
        for box in boxes:
            class_id = int(box.cls[0])
            rows.append(
                {
                    "label": names[class_id],
                    "confidence": round(float(box.conf[0]), 3),
                }
            )
        table = pd.DataFrame(rows).sort_values("confidence", ascending=False)
        counts = table["label"].value_counts().rename_axis("label").reset_index(name="count")
        st.dataframe(counts, hide_index=True, width="stretch")
        st.dataframe(table, hide_index=True, width="stretch")

st.subheader("What the notebook found")
st.markdown(
    """
The same object can change label from one frame to the next after the grey mask.

**Highway clip, frames 205–210** (under a quarter of a second at 24 fps): nothing, then 1 train, then 1 cow, then nothing, then 2 trains, then nothing.

**Intersection clip, frames 162–166:** a background object flickers between bus, tv, and no detection, while the person and car counts also shift by one or two.

That flicker is why a single-frame confidence score is not a stable description of the scene. Shadows, occlusion, and the hard edge of the mask all contribute.
"""
)
