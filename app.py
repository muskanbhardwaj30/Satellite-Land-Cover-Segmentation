"""
app.py
======
Streamlit dashboard for the trained U-Net land cover segmentation model:
single-image segmentation + multi-temporal change detection.

IMPORTANT — what this file does and does NOT do:
  - It does NOT change the model architecture (model.py untouched).
  - It does NOT retrain or modify models/best_model.keras in any way.
  - It does NOT change the number of classes (still config.NUM_CLASSES).
  - It does NOT change the preprocessing the model actually sees: every
    tensor handed to model.predict() is still produced by dataset.py's
    resize_image() + normalize_image(), byte-for-byte identical to what
    was used during training. Only *display* post-processing (upscaling
    a prediction back to the uploaded image's native resolution so it
    isn't shown as a blurry 256x256 thumbnail) was added, and it happens
    strictly after the model has already made its prediction.

Bugs fixed vs. the previous version of this file (see chat explanation
for full details): the "Original Image" panel was silently showing the
resized 256x256 tensor instead of the actual uploaded image; the Change
Detection tab passed nested dictionaries straight into st.metric(),
which only accepts str/int/float/None and would error or render
incorrectly; and every st.image() call used the `use_container_width`
keyword, which Streamlit has deprecated and removed in current releases
in favor of `width="stretch"` — left as-is, this would have crashed the
app the moment a current Streamlit version was used.
"""

import hashlib
import io
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import config
from change_detection import (
    build_category_maps,
    compute_change_map,
    compute_change_statistics,
)
from dataset import normalize_image, resize_image
from metrics import masks_to_labels
from utils.helpers import label_mask_to_rgb, load_model_safely

# ==========================================================================
# PAGE CONFIG
# ==========================================================================
st.set_page_config(
    page_title="Satellite Land Cover Segmentation",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================================================
# STYLE (cards, header banner, legend swatches — presentation only)
# ==========================================================================
CUSTOM_CSS = """
<style>
.app-header {
    padding: 1.25rem 1.5rem;
    border-radius: 14px;
    background: linear-gradient(135deg, #0f2a3f 0%, #16455e 55%, #1c6e8c 100%);
    margin-bottom: 1.25rem;
}
.app-header h1 {
    color: #ffffff;
    font-size: 1.7rem;
    margin: 0 0 0.25rem 0;
}
.app-header p {
    color: #cfe8f3;
    margin: 0;
    font-size: 0.95rem;
}
.stat-card {
    background: rgba(127,127,127,0.07);
    border: 1px solid rgba(127,127,127,0.18);
    border-radius: 12px;
    padding: 0.75rem 0.9rem;
    text-align: center;
    height: 100%;
}
.stat-card-label {
    font-size: 0.80rem;
    font-weight: 600;
    opacity: 0.85;
    margin-bottom: 0.15rem;
}
.stat-card-value {
    font-size: 1.4rem;
    font-weight: 700;
    line-height: 1.2;
}
.stat-card-sub {
    font-size: 0.75rem;
    opacity: 0.7;
    margin-top: 0.15rem;
}
.dominant-banner {
    background: rgba(28,110,140,0.12);
    border-left: 4px solid #1c6e8c;
    border-radius: 8px;
    padding: 0.6rem 0.9rem;
    margin-bottom: 0.9rem;
    font-size: 0.95rem;
}
.legend-row {
    display: flex;
    align-items: center;
    font-size: 0.88rem;
    margin-bottom: 0.35rem;
}
.legend-swatch {
    width: 13px;
    height: 13px;
    border-radius: 4px;
    margin-right: 0.5rem;
    display: inline-block;
    border: 1px solid rgba(127,127,127,0.4);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==========================================================================
# COMPATIBILITY HELPERS
# ==========================================================================
def show_image(image, caption: str = None):
    """
    Render an image so it fills its container, compatible with both
    older Streamlit (needs use_container_width=True) and current/newer
    Streamlit (which replaced that with width="stretch" and has removed
    use_container_width). Tries the modern argument first and falls back
    automatically, so the app keeps working regardless of which
    Streamlit version is installed at presentation time.
    """
    try:
        st.image(image, caption=caption, width="stretch")
    except TypeError:
        st.image(image, caption=caption, use_container_width=True)


def _file_cache_key(uploaded_file) -> str:
    """
    Stable cache key for an uploaded file's contents. Streamlit reruns
    the whole script on every widget interaction (e.g. moving the
    opacity slider) — without this key, the model would be re-run on
    every single interaction even though the uploaded image hasn't
    changed. Used to skip redundant inference (see st.session_state use
    below), which is the main performance win available without
    touching the model itself.
    """
    return hashlib.md5(uploaded_file.getvalue()).hexdigest()


def _load_rgb(uploaded_file) -> np.ndarray:
    """Decode an uploaded file into an RGB uint8 numpy array."""
    return np.array(Image.open(io.BytesIO(uploaded_file.getvalue())).convert("RGB"))


# ==========================================================================
# CORE INFERENCE / STATISTICS (pure functions — no Streamlit calls, so
# they can be unit-tested independently of the UI)
# ==========================================================================
def run_segmentation(model, original_rgb: np.ndarray) -> dict:
    """
    Run the trained U-Net on one RGB image.

    Preprocessing here is byte-for-byte identical to training: resize_image()
    (bilinear resize to config.IMAGE_HEIGHT x config.IMAGE_WIDTH) followed
    by normalize_image() (uint8 [0,255] -> float32 [0,1]), both imported
    directly from dataset.py rather than re-implemented, so there is no
    risk of inference-time preprocessing drifting from training-time
    preprocessing.

    The predicted label mask is additionally upscaled back to the
    original image's resolution using nearest-neighbor interpolation
    (which preserves exact class ids, unlike bilinear/linear resizing)
    purely so it can be displayed and downloaded at a useful resolution.
    The model itself only ever sees the 256x256 tensor.

    Args:
        model: Loaded Keras U-Net model.
        original_rgb: The uploaded image, at its native resolution.

    Returns:
        Dict with the original image, the raw 256x256 label mask, the
        label mask upscaled to native resolution, its RGB rendering, and
        summary statistics (see summarize_labels()).
    """
    resized = resize_image(original_rgb)
    normalized = normalize_image(resized)

    pred = model.predict(np.expand_dims(normalized, axis=0), verbose=0)
    labels_256 = masks_to_labels(pred)[0]

    h, w = original_rgb.shape[:2]
    labels_native = cv2.resize(labels_256, (w, h), interpolation=cv2.INTER_NEAREST)
    mask_rgb_native = label_mask_to_rgb(labels_native)

    return {
        "original": original_rgb,
        "labels_256": labels_256,
        "labels_native": labels_native,
        "mask_rgb_native": mask_rgb_native,
        "stats": summarize_labels(labels_256),
    }


def summarize_labels(labels: np.ndarray) -> list:
    """
    Build a list of per-class statistics (pixel count + percentage of
    the image), sorted by area descending so the dominant class is
    always first.
    """
    total = int(labels.size)
    unique, counts = np.unique(labels, return_counts=True)
    rows = []
    for cls_id, cnt in zip(unique, counts):
        rows.append({
            "class_id": int(cls_id),
            "name": config.CLASS_NAMES[int(cls_id)],
            "color": config.CLASS_COLORS[int(cls_id)],
            "pixels": int(cnt),
            "percent": float(100.0 * cnt / total),
        })
    rows.sort(key=lambda r: r["percent"], reverse=True)
    return rows


def make_overlay(original_rgb: np.ndarray, mask_rgb: np.ndarray, alpha: float) -> np.ndarray:
    """Alpha-blend the colored prediction mask over the original image."""
    return cv2.addWeighted(original_rgb, 1 - alpha, mask_rgb, alpha, 0)


# Named change categories shown as cards in the Change Detection tab, with
# a short icon + human label for each key produced by
# change_detection.compute_change_statistics().
_CHANGE_CATEGORY_DISPLAY = [
    ("urban_growth", "🏙️", "Urban Growth"),
    ("forest_loss", "🌳", "Vegetation Loss"),
    ("flood_affected_area", "🌊", "Flood-Affected Area"),
    ("bare_land_increase", "🏜️", "Bare Land Increase"),
]


def format_change_categories(stats: dict) -> list:
    """
    Flatten the four named change categories out of
    compute_change_statistics()'s nested dict into simple display rows.

    This is the fix for the original bug: compute_change_statistics()
    returns values like stats["urban_growth"] = {"pixels": ..., "area_m2":
    ..., "area_hectares": ..., "percent_of_total": ...} — a dict, not a
    scalar. Passing that dict straight into st.metric() (which only
    accepts str/int/float/None) is what broke the previous version's
    Change Detection summary. Here we pull out only the scalar fields we
    want to show, per category, before anything reaches a Streamlit widget.
    """
    rows = []
    for key, icon, label in _CHANGE_CATEGORY_DISPLAY:
        entry = stats.get(key, {})
        rows.append({
            "key": key,
            "icon": icon,
            "label": label,
            "pixels": entry.get("pixels", 0),
            "area_hectares": entry.get("area_hectares", 0.0),
            "percent_of_total": entry.get("percent_of_total", 0.0),
        })
    return rows


def format_per_class_table(stats: dict) -> pd.DataFrame:
    """Flatten stats['per_class'] into a tidy before/after DataFrame."""
    rows = []
    for name, entry in stats.get("per_class", {}).items():
        rows.append({
            "Class": name.replace("_", " ").title(),
            "Before (px)": entry["before"]["pixels"],
            "After (px)": entry["after"]["pixels"],
            "Delta (px)": entry["delta_pixels"],
            "Delta (% of image)": round(entry["delta_percent_of_total"], 3),
        })
    return pd.DataFrame(rows)


def render_stat_cards(rows: list, columns) -> None:
    """Render a list of {label, value, sub, color} dicts as styled cards."""
    for col, row in zip(columns, rows):
        r, g, b = row.get("color", (28, 110, 140))
        with col:
            st.markdown(
                f'<div class="stat-card" style="border-top:4px solid rgb({r},{g},{b});">'
                f'<div class="stat-card-label">{row["label"]}</div>'
                f'<div class="stat-card-value">{row["value"]}</div>'
                f'<div class="stat-card-sub">{row["sub"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ==========================================================================
# MODEL LOADING (cached — loaded once per server session)
# ==========================================================================
@st.cache_resource(show_spinner=False)
def get_model():
    return load_model_safely(config.BEST_MODEL_PATH)


# ==========================================================================
# SIDEBAR
# ==========================================================================
with st.sidebar:
    st.markdown("## 🛰️ Land Cover AI")
    st.caption("U-Net segmentation · DeepGlobe-trained")
    st.divider()

    st.markdown("### 🎨 Class Legend")
    for cls_id, name in enumerate(config.CLASS_NAMES):
        r, g, b = config.CLASS_COLORS[cls_id]
        st.markdown(
            f'<div class="legend-row">'
            f'<span class="legend-swatch" style="background-color: rgb({r},{g},{b});"></span>'
            f'{name.replace("_", " ").title()}</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("### ⚙️ Display Settings")
    overlay_alpha = st.slider(
        "Overlay opacity", min_value=0.0, max_value=1.0, value=0.5, step=0.05,
        help="Only affects how the overlay is drawn — does not re-run the model.",
    )

    st.divider()
    with st.expander("ℹ️ Model Info"):
        st.write(f"**Input size:** {config.IMAGE_HEIGHT} × {config.IMAGE_WIDTH} px")
        st.write(f"**Classes:** {config.NUM_CLASSES}")
        st.write(f"**Weights file:** `{os.path.basename(config.BEST_MODEL_PATH)}`")
        st.caption(
            "Predictions are computed at the model's native resolution above, "
            "then upscaled for display — the model itself is never modified."
        )

# ==========================================================================
# HEADER
# ==========================================================================
st.markdown(
    '<div class="app-header">'
    '<h1>🛰️ Satellite Land Cover Segmentation &amp; Change Detection</h1>'
    '<p>U-Net semantic segmentation with multi-temporal change analysis</p>'
    '</div>',
    unsafe_allow_html=True,
)

# ==========================================================================
# LOAD MODEL
# ==========================================================================
try:
    with st.spinner("Loading trained U-Net model..."):
        model = get_model()
except Exception as exc:  # noqa: BLE001 - surfaced to the user, not swallowed
    st.error(f"❌ Failed to load model from `{config.BEST_MODEL_PATH}`.\n\n**Details:** {exc}")
    st.stop()

tab1, tab2 = st.tabs(["🌍 Segmentation", "🔄 Change Detection"])

# ==========================================================================
# TAB 1 — SEGMENTATION
# ==========================================================================
with tab1:
    uploaded = st.file_uploader(
        "Upload a satellite image",
        type=["jpg", "jpeg", "png", "tif", "tiff"],
        key="seg_uploader",
    )

    if uploaded is not None:
        cache_key = _file_cache_key(uploaded)

        if st.session_state.get("seg_cache_key") != cache_key:
            try:
                with st.spinner("Running segmentation..."):
                    t0 = time.perf_counter()
                    original_rgb = _load_rgb(uploaded)
                    result = run_segmentation(model, original_rgb)
                    elapsed = time.perf_counter() - t0
                st.session_state["seg_cache_key"] = cache_key
                st.session_state["seg_result"] = result
                st.session_state["seg_elapsed"] = elapsed
                st.success(f"✅ Segmentation complete in {elapsed:.2f}s")
            except Exception as exc:  # noqa: BLE001
                st.error(f"❌ Could not process this image.\n\n**Details:** {exc}")
                st.stop()

        result = st.session_state["seg_result"]
        overlay = make_overlay(result["original"], result["mask_rgb_native"], overlay_alpha)

        col1, col2 = st.columns(2)
        with col1:
            show_image(result["original"], caption="Original Image")
        with col2:
            show_image(overlay, caption=f"Overlay (opacity {overlay_alpha:.2f})")

        with st.expander("🎭 View predicted mask only"):
            show_image(result["mask_rgb_native"], caption="Predicted Land Cover Mask")
            st.caption(
                f"Predicted at {config.IMAGE_HEIGHT}×{config.IMAGE_WIDTH} and upscaled "
                f"(nearest-neighbor) to the original {result['original'].shape[1]}×"
                f"{result['original'].shape[0]} resolution for display."
            )

        st.divider()
        st.markdown("### 📊 Land Cover Statistics")

        stats = result["stats"]
        dominant = stats[0]
        st.markdown(
            f'<div class="dominant-banner">🏆 Dominant class: '
            f'<b>{dominant["name"].replace("_", " ").title()}</b> '
            f'— {dominant["percent"]:.1f}% of the image '
            f'({dominant["pixels"]:,} px)</div>',
            unsafe_allow_html=True,
        )

        card_rows = [
            {
                "label": row["name"].replace("_", " ").title(),
                "value": f'{row["percent"]:.1f}%',
                "sub": f'{row["pixels"]:,} px',
                "color": row["color"],
            }
            for row in stats
        ]
        render_stat_cards(card_rows, st.columns(len(card_rows)))

        st.divider()
        st.markdown("### ⬇️ Download Results")

        mask_buf = io.BytesIO()
        Image.fromarray(result["mask_rgb_native"]).save(mask_buf, format="PNG")
        overlay_buf = io.BytesIO()
        Image.fromarray(overlay).save(overlay_buf, format="PNG")
        stats_json = json.dumps(stats, indent=2).encode("utf-8")

        d1, d2, d3 = st.columns(3)
        d1.download_button("📥 Mask (PNG)", mask_buf.getvalue(), "predicted_mask.png", "image/png")
        d2.download_button("📥 Overlay (PNG)", overlay_buf.getvalue(), "overlay.png", "image/png")
        d3.download_button("📥 Statistics (JSON)", stats_json, "land_cover_stats.json", "application/json")
    else:
        st.info("👆 Upload a satellite image to run segmentation.")

# ==========================================================================
# TAB 2 — CHANGE DETECTION
# ==========================================================================
with tab2:
    st.markdown("Upload two images of the **same location** from different dates to detect changes.")

    c1, c2 = st.columns(2)
    with c1:
        before_file = st.file_uploader("📅 BEFORE image", type=["jpg", "jpeg", "png"], key="before")
    with c2:
        after_file = st.file_uploader("📅 AFTER image", type=["jpg", "jpeg", "png"], key="after")

    if before_file is not None and after_file is not None:
        cd_key = _file_cache_key(before_file) + "_" + _file_cache_key(after_file)

        if st.session_state.get("cd_cache_key") != cd_key:
            try:
                with st.spinner("Segmenting both dates and computing change statistics..."):
                    t0 = time.perf_counter()
                    before_rgb = _load_rgb(before_file)
                    after_rgb = _load_rgb(after_file)

                    before_result = run_segmentation(model, before_rgb)
                    after_result = run_segmentation(model, after_rgb)

                    change_map = compute_change_map(before_result["labels_256"], after_result["labels_256"])
                    cd_stats = compute_change_statistics(before_result["labels_256"], after_result["labels_256"])
                    category_maps = build_category_maps(before_result["labels_256"], after_result["labels_256"])
                    elapsed = time.perf_counter() - t0

                st.session_state["cd_cache_key"] = cd_key
                st.session_state["cd_data"] = {
                    "before_result": before_result,
                    "after_result": after_result,
                    "change_map": change_map,
                    "stats": cd_stats,
                    "category_maps": category_maps,
                }
                st.success(f"✅ Change detection complete in {elapsed:.2f}s")
            except Exception as exc:  # noqa: BLE001
                st.error(f"❌ Could not process these images.\n\n**Details:** {exc}")
                st.stop()

        data = st.session_state["cd_data"]
        cd_stats = data["stats"]

        col1, col2, col3 = st.columns(3)
        with col1:
            show_image(data["before_result"]["mask_rgb_native"], caption="Before — Segmentation")
        with col2:
            show_image(data["after_result"]["mask_rgb_native"], caption="After — Segmentation")
        with col3:
            show_image(data["change_map"] * 255, caption="Changed Pixels (white = changed)")

        st.divider()
        st.markdown("### 📈 Change Detection Summary")

        headline = st.columns(3)
        headline[0].metric("Total Area Changed", f"{cd_stats['percent_changed']:.2f}%")
        headline[1].metric("Changed Pixels", f"{cd_stats['changed_pixels']:,}")
        headline[2].metric(
            "Significant Change?",
            "Yes ⚠️" if cd_stats["significant_change_flag"] else "No ✅",
        )

        st.markdown("#### Named Change Categories")
        category_rows = format_change_categories(cd_stats)
        card_rows = [
            {
                "label": f'{row["icon"]} {row["label"]}',
                "value": f'{row["percent_of_total"]:.2f}%',
                "sub": f'{row["pixels"]:,} px · {row["area_hectares"]:.2f} ha',
                "color": (28, 110, 140),
            }
            for row in category_rows
        ]
        render_stat_cards(card_rows, st.columns(len(card_rows)))

        with st.expander("🗺️ Detailed change category maps"):
            maps = data["category_maps"]
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                show_image(maps["urban_expansion"], caption="Urban Expansion")
            with m2:
                show_image(maps["deforestation"], caption="Deforestation")
            with m3:
                show_image(maps["flood"], caption="Flood")
            with m4:
                show_image(maps["bare_land_increase"], caption="Bare Land Increase")

        with st.expander("📋 Per-class before vs. after breakdown"):
            st.dataframe(format_per_class_table(cd_stats))

        st.divider()
        st.markdown("### ⬇️ Download Change Report")
        cd_stats_json = json.dumps(cd_stats, indent=2).encode("utf-8")
        st.download_button(
            "📥 Change Statistics (JSON)", cd_stats_json, "change_statistics.json", "application/json"
        )
    else:
        st.info("👆 Upload both a BEFORE and an AFTER image to run change detection.")