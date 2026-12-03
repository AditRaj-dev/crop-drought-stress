"""Web interface. Run from the project root: streamlit run app/streamlit_app.py"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.inference import Pipeline  # noqa: E402
from src.transforms import load_image  # noqa: E402

STAGE1 = os.environ.get("STAGE1_CKPT", "checkpoints/stage1_efficientnet_b0.pth")
STAGE2 = os.environ.get("STAGE2_CKPT", "checkpoints/stage2_efficientnet_b0.pth")
LABELS = {"0_no_stress": "No visible drought stress", "1_drought_stress": "Visible drought stress",
          "1_mild": "Mild visible stress",
          "2_moderate": "Moderate visible stress", "3_severe": "Severe visible stress"}

st.set_page_config(page_title="Crop Drought-Stress Check", page_icon="🌾", layout="centered")
st.title("Visual crop drought-stress check")
st.caption("Upload a phone or drone photo of a crop field. Step 1 checks that it shows farmland. "
           "Step 2 estimates visible drought stress.")


@st.cache_resource
def get_pipeline():
    return Pipeline(STAGE1, STAGE2)


if not (os.path.exists(STAGE1) and os.path.exists(STAGE2)):
    st.error(f"Model files not found. Train them first, then place them at `{STAGE1}` and `{STAGE2}`.")
    st.stop()

file = st.file_uploader("Field photo", type=["jpg", "jpeg", "png", "webp"])
if file:
    try:
        img = load_image(file)
    except Exception:
        st.error("This file is not a readable image.")
        st.stop()
    st.image(img, width="stretch")
    with st.spinner("Analysing…"):
        r = get_pipeline().predict(img)

    if r["status"] == "rejected":
        st.error(r["reason"])
    elif r["status"] == "uncertain":
        st.warning(r["reason"])
    else:
        st.success(f"**{LABELS.get(r['class'], r['class'])}** — confidence {r['confidence']:.0%}")
        st.info(r["notice"])
    if "probabilities" in r:
        st.subheader("Class probabilities")
        st.bar_chart({LABELS.get(k, k): v for k, v in r["probabilities"].items()})
    st.caption(f"Agricultural-scene probability: {r.get('agricultural_probability', 0):.0%}")

st.divider()
st.caption("Limitations: a photo cannot measure soil moisture or rainfall. Disease, pests, nutrient deficiency "
           "and harvest stage can look like drought. Treat results as an estimate, not a diagnosis.")
