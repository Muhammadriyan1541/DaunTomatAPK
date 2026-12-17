PROYEK ANDROID - DETEKSI DAUN TOMAT YOLOv8s
Model berasal dari weights/best.onnx pada ZIP hasil training yang diberikan.
Kelas: bacterial_spot, early_blight, healthy, late_blight, leaf_mold,
mosaic_virus, septoria_spot, spotted_spider_mites, target_spot, yellow_leaf_curl.

CARA MEMBUAT APK:
1. Ekstrak ZIP proyek ini.
2. Buka folder DaunTomatAPK_Project melalui Android Studio (Open).
3. Tunggu Gradle Sync dan unduh komponen yang diminta.
4. Pilih Build > Build Bundle(s) / APK(s) > Build APK(s).
5. APK biasanya muncul di app/build/outputs/apk/debug/app-debug.apk.

CATATAN PENTING:
Ini adalah proyek Android Studio, BUKAN file APK yang sudah dikompilasi.
Lingkungan pembuatan di sini tidak memiliki Android SDK/Gradle, jadi APK belum dapat
dibangun dan diuji langsung. Model ONNX YOLOv8 menggunakan input 640x640 dan output
standar deteksi YOLOv8. Implementasi awal ini melakukan pemilihan kelas berdasarkan
confidence tertinggi, belum menggambar bounding box/NMS dan menggunakan resize langsung
(bukan letterbox). Validasi hasil di perangkat wajib dilakukan sebelum dipakai sebagai
alat diagnosis. Aplikasi ini merupakan prototipe penelitian, bukan diagnosis pertanian
profesional.
