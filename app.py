import streamlit as st
from ultralytics import YOLO
from PIL import Image

st.set_page_config(
    page_title="Deteksi Penyakit Daun Tomat",
    page_icon="🍅"
)

st.title("🍅 Deteksi Penyakit Daun Tomat")
st.write("Deteksi penyakit daun tomat menggunakan YOLOv8s.")

@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

foto = st.file_uploader(
    "Upload foto daun tomat",
    type=["jpg", "jpeg", "png"]
)

conf = st.slider(
    "Confidence minimum",
    0.1, 0.9, 0.25, 0.05
)

if foto is not None:
    gambar = Image.open(foto).convert("RGB")
    st.image(gambar, caption="Foto asli")

    if st.button("Deteksi Penyakit"):
        with st.spinner("Sedang mendeteksi..."):
            hasil = model.predict(
                gambar,
                conf=conf,
                imgsz=640,
                verbose=False
            )[0]

        gambar_box = hasil.plot()[..., ::-1]

        st.image(
            gambar_box,
            caption="Hasil Bounding Box"
        )

        st.subheader("Hasil Deteksi")

        if len(hasil.boxes) == 0:
            st.warning("Tidak ada daun terdeteksi.")
        else:
            for b in hasil.boxes:
                nama = model.names[int(b.cls[0])]
                skor = float(b.conf[0]) * 100
                st.success(f"{nama}: {skor:.1f}%")
