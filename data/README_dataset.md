# Dataset Aksara Jawa Nglegena (20 kelas)

Kelompok **4**: Permana Eka Prayoga (24090620005) dan Fatih Udha Ahdana (24090620033)
D4 Teknik Elektronika, Universitas Negeri Yogyakarta

Kelas: ha na ca ra ka da ta sa wa la pa dha ja ya nya ma ga ba tha nga

## 1. Tautan unduhan (Google Drive)
- Dataset (data mentah publik + mandiri, berikut hasil split): **https://drive.google.com/file/d/1GqUYqNnyYgBgZv3fzH2xNk2NZEu0_9_v/view?usp=sharing**
- Bobot model terbaik: `models/best_model.pth` (4,6 MB, sudah ada di repositori ini).

## 2. Sumber data

| Sumber | Keterangan | Jumlah |
|---|---|---|
| Publik 1: Hanacaraka Dataset (Kaggle) | "Aksara Jawa / Hanacaraka" (Rengga Prakoso Nugroho). Sumber asli: github.com/vzrenggamani/aksarajawa-hanacaraka. Sebagian besar ditulis secara digital lewat papan tulis online, sebagian ditulis manual lalu dipindai; resolusi di bawah 500x500 piksel. **Lisensi: CC0 1.0 Universal** (berkas `LICENSE` ikut dalam dataset). | 1.579 gambar mentah (sekitar 79 per kelas); 1.561 lolos prapemrosesan |
| Publik 2: kompilasi tulisan tangan (diterima dari Fatih) | Kompilasi yang menghimpun dataset dari **Kaggle**, **Mendeley Data**, dan **GitHub**, ditambah **tulisan Fatih sendiri**. Sebagian gambar adalah hasil augmentasi dari pembuat kompilasi. Arsip tidak menyertakan README atau lisensi, sehingga judul dan lisensi tiap sumber belum terverifikasi. 9.942 gambar lolos audit duplikat (sha256). Folder `variations` tidak dipakai karena berisiko duplikat. Pada folder, berkas diberi awalan `jawa_`. | Maksimal 250 per kelas (4.706 gambar; kelas `tha` dan `nga` hanya 103) |
| Mandiri | Direkam kelompok dengan kamera bawaan laptop memakai `src/collect_data.py` | 30 sampel per kelas (600 gambar) |

Tulisan Fatih di dalam kompilasi tidak dapat dipisahkan dari sumbernya, sehingga tidak dihitung sebagai data mandiri. Data mandiri hanya berarti rekaman webcam kelompok (600 gambar).

## 3. Protokol pengambilan data mandiri
- Penulis: satu penulis, Permana Eka Prayoga (kode `yoga` pada nama berkas).
- Alat tulis: spidol hitam tebal dan bolpen hitam (goresan lebih tipis).
- Kertas: kertas putih bergaris (kertas buku) yang dipotong kecil.
- Kamera: Integrated Camera pada laptop Lenovo IdeaPad Slim 1 14AMN7, resolusi 640x480. Area ROI yang disimpan berukuran 264x264 piksel.
- Variasi kondisi yang tampak pada sampel: tingkat cahaya berbeda (kecerahan rata-rata ROI 91-210 dari 255), kertas miring atau berada di sisi kotak, bayangan dan pantulan cahaya pada kertas, warna kertas yang bergeser karena cahaya, dua ketebalan goresan, dan jari yang terlihat di tepi gambar.
- Waktu pengambilan: 1-2 Desember 2026 (sekitar pukul 21.10 sampai 00.03 WIB), dalam 4 sesi, di dalam kamar di Klaten.
- Direkam dalam ROI persegi di tengah layar, tanpa di-mirror (aksara asimetris).

## 4. Spesifikasi perangkat (pengambilan data, pengukuran FPS, dan uji 10 aksara)

| Komponen | Spesifikasi |
|---|---|
| Laptop | Lenovo IdeaPad Slim 1 14AMN7 |
| Prosesor | AMD Ryzen 3 7320U |
| Core / Thread | 4 Core / 8 Thread |
| Kecepatan | 2,4-4,1 GHz |
| RAM | 8 GB LPDDR5-5500 |
| Konfigurasi RAM | Dual Channel |
| GPU | AMD Radeon 610M (tidak dipakai untuk model) |
| Kamera | Integrated Camera |
| Resolusi kamera | 640 x 480 |
| Pemrosesan model | CPU |

## 5. Pembagian data (split)
- Split dilakukan **sebelum** augmentasi, secara stratified per (kelas, sumber), dengan seed 42.
- Perbandingan sekitar 70% train, 15% validasi, 15% test.
- Untuk kompilasi, gambar yang berasal dari **grup yang sama** (hasil audit) selalu berada di satu split, supaya tidak ada kebocoran data.
- Total gambar diproses: 6.867 (18 gambar Hanacaraka dilewati karena kosong setelah prapemrosesan).

| Sumber | Train | Validasi | Test | Total |
|---|---|---|---|---|
| Hanacaraka | 1.087 | 238 | 236 | 1.561 |
| Kompilasi | 3.278 | 714 | 714 | 4.706 |
| Mandiri | 440 | 80 | 80 | 600 |
| **Total** | **4.805** | **1.032** | **1.030** | **6.867** |

Data mandiri per kelas: sekitar 22 train, 4 validasi, 4 test. Statistik rinci per kelas dan per sumber: `data/split_stats.csv`. Daftar semua file beserta split-nya: `data/split_manifest.csv`. Di dalam berkas tersebut, kompilasi bernama sumber `jawa`.

## 6. Augmentasi (hanya pada data train, saat pelatihan)
Rotasi +-10 derajat, skala 0,85-1,15, geser +-8%, shear +-8 derajat (masing-masing peluang 0,9), perspektif ringan 0,02-0,06 (peluang 0,3), dilasi atau erosi 3x3 untuk variasi ketebalan goresan (masing-masing peluang 0,2). Tidak memakai flip karena aksara bersifat asimetris.

## 7. Struktur folder
```
data/raw/public/<kelas>/*.png|jpg      # Hanacaraka (nama angka) + kompilasi (awalan jawa_)
data/raw/own/<kelas>/own_yoga_*.jpg    # data mandiri
data/raw/jawa_groups.csv               # peta grup untuk split bebas kebocoran
data/processed/{train,val,test}/<kelas>/*.png   # dibuat oleh build_dataset.py
```

## 8. Cara menjalankan
Python 3.11.9. Dari root proyek (PowerShell):
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# bangun ulang dataset dari data mentah (opsional)
python src/import_jawa.py --zip <Jawa.zip> --audit <audited_rows.json> --max-per-class 250
python src/build_dataset.py

# latih model
python src/train.py --model custom --epochs 15 --lrs 1e-3 --balance
python src/train.py --model mobilenet --epochs 15 --lrs 1e-3 --balance

# evaluasi (hasil di results/)
python src/evaluate.py --robust

# demo real-time
python src/app_realtime.py --model models/best_model.pth --profile
```

## 9. Keterbatasan
- Data mandiri berasal dari **satu** penulis, sehingga generalisasi ke tulisan orang lain belum diuji secara sistematis.
- Data test mandiri hanya 80 gambar, sehingga akurasinya kasar (satu kesalahan menggeser sekitar 1,25 poin).
- Kelas `tha` dan `nga` lebih sedikit datanya (sekitar 150 gambar latih) dibanding kelas lain (sekitar 250).
- Judul, tautan, dan lisensi asli tiap sumber dalam kompilasi (Kaggle, Mendeley Data, GitHub, dan tulisan Fatih) belum terverifikasi.
