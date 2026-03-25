"""
app.py — ScanSure AI v3
Full Streamlit frontend with:
  - MRI upload
  - Tumor classification (Tumor / No Tumor + confidence)
  - Segmentation mask overlay
  - Confidence heatmap
  - Rule-based medical summary
  - Probability distribution chart

Run:
    streamlit run app.py
"""

import io
import os
import sys
import numpy as np
import streamlit as st
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image

from model import TumorClassifier, SegmentationUNet
from predict import predict, generate_summary, load_models

# ──────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ScanSure AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');
  html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #080d14;
    color: #c8d6e8;
  }
  section[data-testid="stSidebar"] { background: #0c1525; border-right: 1px solid #1d2f45; }
  .hero { padding: 2rem 0 1.4rem; border-bottom: 1px solid #1d3050; margin-bottom: 2rem; }
  .hero h1 { font-family: 'Syne', sans-serif; font-weight: 800; font-size: 2.8rem; color: #e0eeff; margin: 0; }
  .hero h1 span { color: #3b9eff; }
  .hero p { font-family: 'Space Mono', monospace; font-size: 0.78rem; color: #5a7a9e; margin: 0.4rem 0 0; text-transform: uppercase; letter-spacing: 0.08em; }
  .metric-card { background: #0c1a2e; border: 1px solid #1d3050; border-radius: 10px; padding: 1rem 1.4rem; margin-bottom: 0.8rem; }
  .metric-card .label { font-family: 'Space Mono', monospace; font-size: 0.68rem; color: #4a6a8e; text-transform: uppercase; letter-spacing: 0.12em; margin-bottom: 4px; }
  .metric-card .value { font-family: 'Space Mono', monospace; font-size: 1.5rem; font-weight: 700; color: #3b9eff; }
  .metric-card .value.ok   { color: #30e88e; }
  .metric-card .value.warn { color: #f5a623; }
  .metric-card .value.bad  { color: #ff4b4b; }
  .panel-header { font-family: 'Space Mono', monospace; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.15em; color: #3b9eff; border-bottom: 1px solid #1d3050; padding-bottom: 6px; margin-bottom: 10px; }
  .finding-box { background: #0a1520; border: 1px solid #1d3050; border-left: 3px solid #3b9eff; border-radius: 8px; padding: 1rem 1.2rem; margin-top: 1rem; font-family: 'Space Mono', monospace; font-size: 0.75rem; line-height: 1.8; color: #8aaac8; }
  .finding-box .finding-title { color: #3b9eff; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.12em; margin-bottom: 8px; }
  .tumor-badge    { display:inline-block; padding:6px 18px; border-radius:6px; font-family:'Space Mono',monospace; font-size:1rem; font-weight:700; background:#ff4b4b22; color:#ff4b4b; border:1px solid #ff4b4b66; }
  .no-tumor-badge { display:inline-block; padding:6px 18px; border-radius:6px; font-family:'Space Mono',monospace; font-size:1rem; font-weight:700; background:#30e88e22; color:#30e88e; border:1px solid #30e88e66; }
  div.stButton > button { background: #3b9eff; color: #080d14; border: none; border-radius: 6px; font-family: 'Space Mono', monospace; font-size: 0.8rem; font-weight: 700; padding: 0.55rem 1.6rem; width: 100%; }
  div.stButton > button:hover { background: #5cb3ff; }
  hr { border-color: #1d3050; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Load models (cached)
# ──────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clf, seg, clf_trained, seg_trained = load_models(device)
    return clf, seg, device, clf_trained, seg_trained


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def apply_colormap(arr, cmap_name="plasma"):
    normed = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    rgba   = cm.get_cmap(cmap_name)(normed)
    return Image.fromarray((rgba[:, :, :3] * 255).astype(np.uint8))


def confidence_bar(value, label):
    color = "#30e88e" if value > 0.8 else ("#f5a623" if value > 0.6 else "#ff4b4b")
    pct   = value * 100
    return f"""
    <div style='margin-bottom:8px'>
      <div style='font-family:Space Mono,monospace;font-size:0.65rem;color:#4a6a8e;margin-bottom:3px'>{label}</div>
      <div style='background:#0c1a2e;border-radius:4px;height:10px;width:100%'>
        <div style='background:{color};width:{pct:.1f}%;height:10px;border-radius:4px'></div>
      </div>
      <div style='font-family:Space Mono,monospace;font-size:0.7rem;color:{color};margin-top:2px'>{pct:.1f}%</div>
    </div>"""


# ──────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.divider()
    threshold = st.slider("Segmentation Threshold", 0.1, 0.9, 0.5, 0.05)
    img_size  = st.selectbox("Input Resolution", [128, 256], index=1)
    cmap      = st.selectbox("Heatmap Colormap", ["plasma", "magma", "inferno", "viridis"], index=0)
    st.divider()
    st.markdown("""
<div style='font-family:Space Mono,monospace;font-size:0.65rem;color:#3a5a78;line-height:1.9'>
MODEL v3<br>
Classifier · EfficientNet-B0<br>
Segmentation · U-Net<br>
Dataset · BraTS 2020<br>
Loss · CrossEntropy + Dice<br><br>
VERSION 3.0
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero">
  <h1>Scan<span>Sure</span> AI</h1>
  <p>EfficientNet Classification · U-Net Segmentation · AI Medical Summary</p>
</div>
""", unsafe_allow_html=True)

clf, seg, device, clf_trained, seg_trained = get_models()

# Status badges
device_color = "#30e88e" if device.type == "cuda" else "#f5a623"
clf_color    = "#30e88e" if clf_trained else "#f5a623"
seg_color    = "#30e88e" if seg_trained else "#f5a623"

b1, b2, b3, _ = st.columns([1, 1, 1, 3])
with b1:
    st.markdown(f"<div style='font-family:Space Mono,monospace;font-size:0.72rem;color:{device_color};padding:6px 12px;background:#0c1a2e;border:1px solid {device_color}33;border-radius:6px;text-align:center'>◉ {'GPU' if device.type=='cuda' else 'CPU'}</div>", unsafe_allow_html=True)
with b2:
    st.markdown(f"<div style='font-family:Space Mono,monospace;font-size:0.72rem;color:{clf_color};padding:6px 12px;background:#0c1a2e;border:1px solid {clf_color}33;border-radius:6px;text-align:center'>◉ {'CLF Trained' if clf_trained else 'CLF Random'}</div>", unsafe_allow_html=True)
with b3:
    st.markdown(f"<div style='font-family:Space Mono,monospace;font-size:0.72rem;color:{seg_color};padding:6px 12px;background:#0c1a2e;border:1px solid {seg_color}33;border-radius:6px;text-align:center'>◉ {'SEG Trained' if seg_trained else 'SEG Random'}</div>", unsafe_allow_html=True)

if not clf_trained or not seg_trained:
    st.warning("⚠ One or both models are using random weights. Run `train_v2.py` first for meaningful results.")

st.divider()

# ──────────────────────────────────────────────────────────────
# Upload
# ──────────────────────────────────────────────────────────────

up_col, _ = st.columns([2, 3])
with up_col:
    st.markdown('<div class="panel-header">📂 Upload MRI Scan</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload axial MRI slice (PNG/JPG/TIFF)",
                                type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                                label_visibility="collapsed")
    run_btn = st.button("▶  Analyse Scan", disabled=(uploaded is None))

result_area = st.empty()

# ──────────────────────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────────────────────

if uploaded and run_btn:
    pil_image = Image.open(io.BytesIO(uploaded.read())).convert("RGB")

    with st.spinner("Running classification + segmentation..."):
        label, confidence, probs, mask_np, overlay_pil = predict(
            pil_image, clf, seg, device,
            threshold=threshold, img_size=img_size
        )

    summary = generate_summary(label, confidence, mask_np, clf_trained, threshold)

    orig_disp = pil_image.resize((256, 256))
    heat_disp = apply_colormap(mask_np, cmap)

    lesion_coverage = float((mask_np > threshold).mean() * 100)
    label_str       = "TUMOR DETECTED" if label == 1 else "NO TUMOR"
    badge_class     = "tumor-badge" if label == 1 else "no-tumor-badge"

    with result_area.container():

        # ── Verdict ───────────────────────────────────────────
        st.markdown(f"""
<div style='text-align:center;padding:1.5rem;background:#0c1a2e;border:1px solid #1d3050;border-radius:12px;margin-bottom:1.5rem'>
  <div class='{badge_class}'>{label_str}</div>
  <div style='font-family:Space Mono,monospace;font-size:0.75rem;color:#4a6a8e;margin-top:0.6rem'>
    Classifier confidence: {confidence*100:.1f}%
  </div>
</div>
""", unsafe_allow_html=True)

        # ── Metric cards ──────────────────────────────────────
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            v_class = "bad" if label == 1 else "ok"
            st.markdown(f"""<div class="metric-card"><div class="label">Prediction</div>
            <div class="value {v_class}">{'Tumor' if label==1 else 'Clear'}</div></div>""", unsafe_allow_html=True)
        with m2:
            c_class = "ok" if confidence > 0.8 else ("warn" if confidence > 0.6 else "bad")
            st.markdown(f"""<div class="metric-card"><div class="label">Confidence</div>
            <div class="value {c_class}">{confidence*100:.1f}%</div></div>""", unsafe_allow_html=True)
        with m3:
            l_class = "ok" if lesion_coverage < 5 else ("warn" if lesion_coverage < 20 else "bad")
            st.markdown(f"""<div class="metric-card"><div class="label">Lesion Coverage</div>
            <div class="value {l_class}">{lesion_coverage:.1f}%</div></div>""", unsafe_allow_html=True)
        with m4:
            st.markdown(f"""<div class="metric-card"><div class="label">Device</div>
            <div class="value">{'GPU' if device.type=='cuda' else 'CPU'}</div></div>""", unsafe_allow_html=True)

        st.divider()

        # ── Probability bars ──────────────────────────────────
        pb_col, img_col = st.columns([1, 3])
        with pb_col:
            st.markdown('<div class="panel-header">Class Probabilities</div>', unsafe_allow_html=True)
            st.markdown(confidence_bar(probs[0], "No Tumor"), unsafe_allow_html=True)
            st.markdown(confidence_bar(probs[1], "Tumor"),    unsafe_allow_html=True)

        # ── Images ────────────────────────────────────────────
        with img_col:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown('<div class="panel-header">Original MRI</div>', unsafe_allow_html=True)
                st.image(orig_disp, use_container_width=True)
            with c2:
                st.markdown('<div class="panel-header">Tumor Overlay</div>', unsafe_allow_html=True)
                st.image(overlay_pil, use_container_width=True)
            with c3:
                st.markdown('<div class="panel-header">Confidence Heatmap</div>', unsafe_allow_html=True)
                st.image(heat_disp, use_container_width=True)

        st.divider()

        # ── Medical Summary ───────────────────────────────────
        st.markdown('<div class="panel-header">🩺 AI Medical Summary</div>', unsafe_allow_html=True)
        st.markdown(f"""
<div class="finding-box">
  <div class="finding-title">Automated Analysis Report</div>
  {summary.replace(chr(10), '<br>')}
</div>
""", unsafe_allow_html=True)

        st.divider()

        # ── Probability distribution ──────────────────────────
        st.markdown('<div class="panel-header">Segmentation Probability Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(9, 2.2), facecolor="#0c1a2e")
        ax.set_facecolor("#080d14")
        ax.hist(mask_np.ravel(), bins=80, color="#3b9eff", alpha=0.85, edgecolor="none")
        ax.axvline(threshold, color="#f5a623", linewidth=1.2, linestyle="--",
                   label=f"Threshold = {threshold}")
        ax.set_xlabel("Predicted Probability", color="#5a7a9e", fontfamily="monospace", fontsize=8)
        ax.set_ylabel("Pixel Count",           color="#5a7a9e", fontfamily="monospace", fontsize=8)
        ax.tick_params(colors="#3a5a78", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#1d3050")
        ax.legend(fontsize=7, facecolor="#0c1a2e", edgecolor="#1d3050", labelcolor="#c8d6e8")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

elif not uploaded:
    with result_area.container():
        st.markdown("""
<div style='margin-top:3rem;text-align:center;padding:4rem 2rem;border:1px dashed #1d3050;border-radius:12px;'>
  <div style='font-size:3rem;margin-bottom:1rem'>🧠</div>
  <div style='font-family:Syne,sans-serif;font-size:1.3rem;font-weight:600;color:#2a4a6e'>
    Upload an MRI scan to begin analysis
  </div>
  <div style='font-family:Space Mono,monospace;font-size:0.72rem;color:#3a5a78;margin-top:0.6rem'>
    Supports PNG · JPG · TIFF · BMP · Axial FLAIR slices recommended
  </div>
</div>
""", unsafe_allow_html=True)
