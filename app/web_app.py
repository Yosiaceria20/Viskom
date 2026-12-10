
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "wastevision_mobilenetv2_final.keras"
CLASS_PATH = BASE_DIR / "models" / "class_mapping.json"

IMAGE_SIZE = (224, 224)

st.set_page_config(
    page_title="WasteVision - Klasifikasi Sampah",
    page_icon="♻️",
    layout="centered"
)

# ==========================================
# 2. MEMUAT MODEL DAN CLASS MAPPING
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_class_mapping():
    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

# ==========================================
# 3. FUNGSI PREDIKSI
# ==========================================

def predict_image(image, model, class_mapping):
    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    confidence = float(predictions[predicted_index])

    predicted_class = class_mapping[str(predicted_index)]

    return predicted_class, confidence, predictions


# ==========================================
# 4. TAMPILAN APLIKASI
# ==========================================

st.title("♻️ WasteVision")
st.subheader("Sistem Klasifikasi Jenis Sampah Berbasis AI")

st.write(
    "Unggah gambar sampah untuk mengetahui kategorinya "
    "menggunakan model MobileNetV2."
)

st.divider()

uploaded_file = st.file_uploader(
    "Pilih gambar sampah",
    type=["jpg", "jpeg", "png"]
)

# ==========================================
# 5. PROSES KLASIFIKASI
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Gambar yang diunggah",
        use_container_width=True
    )

    if st.button("Klasifikasikan Sampah", type="primary"):

        try:
            if not MODEL_PATH.exists():
                st.error("File model tidak ditemukan!")
                st.stop()

            if not CLASS_PATH.exists():
                st.error("File class_mapping.json tidak ditemukan!")
                st.stop()

            with st.spinner("Model sedang menganalisis gambar..."):

                model = load_model()
                class_mapping = load_class_mapping()

                predicted_class, confidence, predictions = predict_image(
                    image,
                    model,
                    class_mapping
                )

            st.success("Klasifikasi berhasil!")

            st.subheader("Hasil Prediksi")

            st.markdown(f"### Jenis Sampah: {predicted_class.upper()}")

            st.metric(
                label="Tingkat Keyakinan (Confidence)",
                value=f"{confidence * 100:.2f}%"
            )

            st.subheader("Probabilitas Setiap Kelas")

            for index, probability in enumerate(predictions):
                class_name = class_mapping[str(index)]

                st.write(
                    f"**{class_name.capitalize()}** — "
                    f"{probability * 100:.2f}%"
                )

                st.progress(float(probability))

        except Exception as error:
            st.error(f"Terjadi kesalahan: {error}")

st.divider()

st.caption("WasteVision | Powered by MobileNetV2")
