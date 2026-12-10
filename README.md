cd# Character Classification with CNN

Proyek ini mengenali satu karakter tulisan tangan dari 62 kelas yang mencakup angka `0–9`, huruf kapital `A–Z`, dan huruf kecil `a–z`. Demo statis menjalankan model CNN terlatih di browser dengan TensorFlow.js. Anda bisa mengunggah gambar dan memilih area crop, atau menulis langsung di papan tulis. Hasil menampilkan karakter prediksi dan tiga skor tertinggi.

## Menjalankan demo di Windows

Siapkan **Python 3.11** dan **Node.js 24**. Jalankan perintah berikut di PowerShell dari root repo, yaitu folder yang berisi `demo/` dan `models/`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r demo\requirements.txt
.\.venv\Scripts\python.exe demo\export_model.py
npm.cmd --prefix demo ci
npm.cmd --prefix demo run build
npm.cmd --prefix demo run preview
```

Buka [http://localhost:4173/](http://localhost:4173/). Demo memakai `models/handwritten_cnn_final.keras` dan urutan label dari `models/class_names.json`. Ekspor dan build dapat dilakukan tanpa dataset dan tanpa pelatihan ulang. Jika build sudah tersedia, cukup jalankan kembali perintah `preview`. Setelah mengubah kode demo, jalankan ulang `build` lalu muat ulang halaman.

## Menggunakan demo

- **File gambar.** Pilih gambar berisi satu karakter. Tarik kotak di pratinjau lalu klik **Prediksi area** untuk menguji bagian tertentu. Sisakan sedikit ruang putih di sekitar karakter.
- **Papan tulis.** Tahan dan geser mouse untuk menulis satu karakter, lalu klik **Prediksi tulisan**. Demo memusatkan coretan pada bidang putih 4:3, lalu merata-ratakan skor dari dua ukuran coretan.

Model menerima input grayscale `64 × 64 × 1` dengan piksel di rentang `0–1`. Gunakan coretan gelap di atas latar terang. Bentuk tulisan, ketebalan garis, kontras, dan crop yang memotong karakter dapat memengaruhi hasil. [Laporan evaluasi](outputs/classification_report.txt) mencatat akurasi sekitar 88% pada 512 gambar uji.

## Dataset dan file proyek

Untuk pelatihan atau evaluasi dengan dataset, loader di [`src/data.py`](src/data.py) membaca manifest bernama `labels.csv` dan mencari file PNG berdasarkan path relatif di kolom `image`. Jika dataset mempunyai `english.csv` dengan kolom `image,label`, salin sebagai `labels.csv` dan letakkan folder gambarnya seperti berikut.

```text
data/raw/
├── labels.csv
└── Img/
    ├── img001-001.png
    └── ...
```

- [`train.py`](train.py) dan [`notebooks/handwritten_cnn.ipynb`](notebooks/handwritten_cnn.ipynb) berisi alur pelatihan dan evaluasi. Dependensi pelatihan ada di [`requirements.txt`](requirements.txt).
- [`demo/`](demo/) berisi antarmuka, preprocessing gambar, dan skrip ekspor model. Build statis dihasilkan di `demo/dist/`.
- [Workflow GitHub Pages](.github/workflows/deploy-demo.yml) memiliki pemicu manual `workflow_dispatch`.
