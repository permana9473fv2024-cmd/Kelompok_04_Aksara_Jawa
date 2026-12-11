"""
Impor data kamera milik teman (struktur: camera/raw/<penulis>/<sesi>/<kelas>/*.png + *.json)
ke data/raw/own/<kelas>/own_<penulis>_<kelas>_<id>.png, supaya bisa dipakai sebagai uji penulis baru:

  python src/import_camera.py --src "D:\\...\\camera\\raw"
  python src/build_dataset.py --holdout-subject a      # seluruh data penulis 'a' jadi TEST
"""
import argparse
import shutil
from pathlib import Path

from config import CLASSES, RAW_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder camera/raw")
    args = ap.parse_args()
    src, n, per = Path(args.src), 0, {}
    for png in sorted(src.glob("*/*/*/*.png")):
        writer, label = png.parts[-4].lower(), png.parts[-2]
        writer = "".join(ch for ch in writer if ch.isalnum())
        if label not in CLASSES or not writer:
            continue
        d = RAW_DIR / "own" / label
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png, d / f"own_{writer}_{label}_{png.stem[:12]}.png")
        n += 1
        per[(writer, label)] = per.get((writer, label), 0) + 1
    print(per)
    print(f"Selesai: {n} gambar kamera diimpor.")


if __name__ == "__main__":
    main()
