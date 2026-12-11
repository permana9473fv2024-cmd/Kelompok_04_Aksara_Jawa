# Pengenalan Aksara Jawa (Nglegena) Tulisan Tangan di Atas Kertas

Computer Vision, Proyek 4. Sistem real-time berbasis webcam untuk 20 aksara nglegena
(ha na ca ra ka da ta sa wa la pa dha ja ya nya ma ga ba tha nga).

Kelompok **4**: Yoga Permana dan Fatih

## Coba cepat (tanpa melatih ulang)
Butuh Python 3.11 dan webcam. Ekstrak zip, buka PowerShell di folder yang berisi README ini, lakukan Instalasi di bawah, lalu:
```
python src/app_realtime.py
```
Tulis satu aksara dengan spidol hitam pada kertas putih, penuhi kotak hijau dengan kertas. Tekan Q untuk keluar.

Tambahan (beberapa aksara sekaligus, kiri ke kanan, maksimal 4, model yang sama):
```
python src/app_multi.py
```
Beri jarak yang jelas antar aksara. Fitur ini tambahan dan belum diukur akurasinya.

Untuk melatih dari awal, ikuti bagian "Alur kerja". Data mentah sudah ada di data/raw, jadi langkah 1-3 dilewati
(mulai dari langkah 4). Pelatihan menimpa bobot di folder models/; salin folder itu dulu bila ingin menyimpannya.

## Mana yang dijalankan?
- `src/app_realtime.py`: aplikasi utama, 1 aksara (yang dievaluasi di laporan).
- `src/app_multi.py`: tambahan, beberapa aksara dalam satu baris (maksimal 4).

## Jika mengambil proyek dari GitHub
Folder `data/raw` dan `data/processed` tidak ikut di repositori. Untuk mencoba kamera, tidak perlu apa-apa lagi.
Untuk melatih atau mengevaluasi, unduh dataset (tautan di `data/README_dataset.md`) lalu ekstrak di folder yang berisi
README ini sehingga terbentuk `data/raw` dan `data/processed`.

## Instalasi
Python 3.11 (diuji pada 3.11.9, Windows).
```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Jika PowerShell menolak aktivasi: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
MobileNetV2 mengunduh bobot ImageNet saat pertama kali dilatih (perlu internet).

## Alur kerja (jalankan dari root repositori)
```
# 1. Data: letakkan dataset publik di data/raw/public/<kelas>/ (nama folder = ha, na, ca, ... lihat src/config.py)
# 2. Data mandiri (webcam), 30 sampel per kelas
python src/collect_data.py --subject <nama> --target 30
# 3. (Opsional) data publik tambahan dari Jawa.zip + file audit duplikat
python src/import_jawa.py --zip <path\Jawa.zip> --audit <path\audited_rows.json> --max-per-class 250
# 4. Split dulu, baru prapemrosesan -> data/processed
python src/build_dataset.py
# 5. Latih dan bandingkan dua arsitektur
python src/train.py --model custom --epochs 15 --lrs 1e-3 --balance
python src/train.py --model mobilenet --epochs 15 --lrs 1e-3 --balance
# 6. Evaluasi: confusion matrix, P/R/F1, error analysis, uji kondisi ekstrem
python src/evaluate.py --robust
# 7. Demo real-time (tekan Q untuk keluar)
python src/app_realtime.py --model models/best_model.pth --profile
```
Dokumentasi dataset (sumber, protokol, split, tautan unduhan): `data/README_dataset.md`.

## Pipeline
1. **Prapemrosesan** (`src/preprocessing.py`): ROI kotak panduan, CLAHE, Gaussian blur, adaptive thresholding,
   morfologi, pembuangan noise, crop dan pemusatan goresan, skeletonize untuk menyeragamkan ketebalan goresan.
2. **Dataset** (`src/build_dataset.py`, `src/dataset.py`): split stratified sebelum augmentasi (tanpa kebocoran data;
   gambar satu grup duplikat selalu satu split). Augmentasi geometris hanya pada data train, tanpa flip.
3. **Model** (`src/models.py`): (A) Custom CNN dari nol, (B) MobileNetV2 dengan backbone ImageNet dan
   lapisan klasifikasi yang dilatih sendiri.
4. **Real-time** (`src/app_realtime.py`): ROI, label, confidence, FPS, top-3, temporal smoothing (rata-rata 5 frame),
   status "Tidak yakin" bila confidence di bawah 0,60. Kamera dibaca di thread terpisah. Frame tidak di-mirror.
5. **Evaluasi** (`src/evaluate.py`): metrik pada data test, akurasi per sumber data, dan 8 skenario ekstrem
   dengan pembanding adaptive threshold vs Otsu.

## Hasil (data test, data yang tidak pernah dilihat model)
| | Custom CNN | MobileNetV2 |
|---|---|---|
| Akurasi | 96,60% | 91,46% |
| F1 macro | 96,60% | 91,12% |
| Akurasi data mandiri (webcam) | 96,25% | 77,50% |
| Parameter | 1,18 juta | 2,25 juta |
| Latensi CPU | 11,3 ms | 20,6 ms |

Model yang dipakai pada aplikasi real-time: Custom CNN (`models/best_model.pth`).
FPS aplikasi: sekitar 23,5 FPS pada CPU (prapemrosesan 3,0 ms, model 15,5 ms per frame; batas kamera sekitar 30 FPS).
Uji ekstrem lengkap: `results/robustness_custom.csv`.

## Catatan
- Gunakan kertas putih polos dan spidol atau bolpen hitam tebal; seluruh isi kotak hijau harus kertas.
- Cahaya sangat redup dan jarak jauh menurunkan akurasi (lihat uji ekstrem).
- Backend kamera `dshow` terukur lebih lambat pada webcam yang diuji (10-15 FPS); gunakan backend bawaan.
- Data mandiri berasal dari satu penulis; test mandiri hanya sekitar 80 gambar.
- Tidak memakai API atau model end-to-end siap pakai; seluruh klasifier dilatih sendiri.
