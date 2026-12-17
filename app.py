import gradio as gr
from ultralytics import YOLO

# Model hasil training YOLOv8s (file best.pt harus satu folder dengan app.py)
model = YOLO("best.pt")


def deteksi(gambar, conf):
    """Terima foto daun, kembalikan foto dengan bounding box + ringkasan teks."""
    if gambar is None:
        return None, "Silakan upload foto daun tomat terlebih dahulu."

    hasil = model.predict(gambar, conf=conf, imgsz=640, verbose=False)[0]

    # r.plot() menghasilkan gambar BGR -> ubah ke RGB untuk ditampilkan
    gambar_box = hasil.plot()[..., ::-1]

    if len(hasil.boxes) == 0:
        return gambar_box, "Tidak ada daun terdeteksi. Coba turunkan nilai confidence."

    baris = []
    for b in hasil.boxes:
        nama = model.names[int(b.cls[0])]
        skor = float(b.conf[0]) * 100
        baris.append(f"- {nama}: {skor:.1f}%")
    return gambar_box, "Hasil deteksi:\n" + "\n".join(baris)


demo = gr.Interface(
    fn=deteksi,
    inputs=[
        gr.Image(type="numpy", label="Upload foto daun tomat"),
        gr.Slider(0.1, 0.9, value=0.25, step=0.05, label="Confidence minimum"),
    ],
    outputs=[
        gr.Image(label="Hasil deteksi (bounding box)"),
        gr.Textbox(label="Ringkasan", lines=6),
    ],
    title="Deteksi Penyakit Daun Tomat (YOLOv8s)",
    description=(
        "Upload foto daun tomat. Model akan menandai daun dengan kotak (bounding box) "
        "dan menyebutkan penyakitnya: bacterial spot, early blight, late blight, leaf mold, "
        "septoria spot, spotted spider mites, target spot, mosaic virus, yellow leaf curl, atau healthy."
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
