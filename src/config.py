"""Konfigurasi global proyek: Pengenalan Aksara Jawa Nglegena."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"          # raw/public/<kelas>/*.jpg  dan  raw/own/<kelas>/*.jpg
PROC_DIR = DATA_DIR / "processed"   # hasil split + prapemrosesan: processed/<split>/<kelas>/*.png
MANIFEST = DATA_DIR / "split_manifest.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# 20 aksara nglegena (Hanacaraka). Nama folder dataset HARUS persis seperti ini (huruf kecil).
CLASSES = [
    "ha", "na", "ca", "ra", "ka",
    "da", "ta", "sa", "wa", "la",
    "pa", "dha", "ja", "ya", "nya",
    "ma", "ga", "ba", "tha", "nga",
]
NUM_CLASSES = len(CLASSES)

IMG_SIZE = 96          # ukuran input model (piksel)
SEED = 42

# Pasangan aksara yang mirip -> dianalisis khusus saat error analysis & demo
SIMILAR_PAIRS = [("ha", "la"), ("pa", "ya"), ("da", "dha"), ("ta", "tha")]
