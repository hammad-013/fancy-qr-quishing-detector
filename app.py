"""Run from the Quishing project root with python -m streamlit run app.py."""
from predict import reconstruct, score, vector
import cv2
import numpy as np
import streamlit as st


def classify(rgb):
    candidate, _ = reconstruct(rgb, early_exit=True)["E_multipoint"]
    if candidate is None or not candidate.usable:
        return None
    features = vector(candidate.repaired)[None]
    value = float(score(features, "LGBM", "rgb")[0])
    return value if np.isfinite(value) else None


def main():
    st.set_page_config(page_title="Quishing Detector", layout="centered")
    st.title("Quishing Detector")
    upload = st.file_uploader("Upload a QR image", type=["png", "jpg", "jpeg", "webp"])
    if upload is None:
        return

    try:
        image = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None:
        st.error("Could not read this image. Try a PNG or JPEG.")
        return

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    st.image(rgb, width=240)
    try:
        with st.spinner("Checking QR code…"):
            result = classify(rgb)
    except cv2.error:
        result = None
    if result is None:
        st.warning("No prediction. Try a clearer image showing the entire QR code.")
        return
    if result >= 0.5:
        st.error("Predicted phishing")
    else:
        st.success("Predicted legitimate")
    st.write(f"Phishing score: **{result:.1%}**")
    st.caption("RGB LightGBM · The destination was not opened. A low score cannot guarantee safety.")


if __name__ == "__main__":
    main()
