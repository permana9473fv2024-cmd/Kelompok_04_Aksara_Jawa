"""Impor dataset publik tambahan (Jawa.zip dari teman) ke data/raw/public/<kelas>/.
Pakai --folder kalau Jawa.zip sudah diekstrak, atau --zip kalau masih berupa zip.
Hanya gambar yang lolos audit yang diambil; folder 'variations' tidak ikut (risiko duplikat)."""
import argparse
import csv
import json
import os
import random
import zipfile
from collections import defaultdict
from pathlib import Path

from config import CLASSES, RAW_DIR, SEED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=None, help="path Jawa.zip")
    ap.add_argument("--folder", default=None, help="folder yang berisi folder 'Jawa' (hasil ekstrak zip)")
    ap.add_argument("--audit", required=True)
    ap.add_argument("--max-per-class", type=int, default=250, help="0 = ambil semua")
    args = ap.parse_args()

    rows = json.load(open(args.audit, encoding="utf-8"))
    by_label = defaultdict(list)
    for r in rows:
        if r["label"] in CLASSES:
            by_label[r["label"]].append(r)

    rng = random.Random(SEED)
    if bool(args.zip) == bool(args.folder):
        raise SystemExit("Isi salah satu: --zip ATAU --folder")
    if args.zip:
        z = zipfile.ZipFile(args.zip)
        members = set(z.namelist())
        read = z.read
    else:
        root = Path(args.folder)
        if not root.exists():
            raise SystemExit(f"Folder tidak ada: {root}")
        index = {}
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d not in (".venv", ".git", "__pycache__", "node_modules")]
            parent = os.path.basename(dp).lower()
            for f in fn:
                index[(parent, f)] = Path(dp) / f

        def key(m):
            p = m.split("/")
            return (p[-2].lower(), p[-1])

        members = {r["member"] for r in rows if key(r["member"]) in index}
        print(f"Folder dipindai: {len(index)} file ditemukan; cocok dengan audit: {len(members)} dari {len(rows)}")
        if not members:
            raise SystemExit("Tidak ada gambar yang cocok. Pastikan --folder menunjuk ke folder yang berisi "
                             "folder 'Jawa' (atau folder di atasnya).")
        read = lambda m: index[key(m)].read_bytes()

    out_csv = RAW_DIR / "jawa_groups.csv"
    n_total, summary = 0, {}
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "label", "group", "sha256", "member"])
        for label in CLASSES:
            items = by_label.get(label, [])
            rng.shuffle(items)
            if args.max_per_class > 0:
                items = items[: args.max_per_class]
            d = RAW_DIR / "public" / label
            d.mkdir(parents=True, exist_ok=True)
            ok = 0
            for r in items:
                if r["member"] not in members:
                    continue
                ext = r["member"].rsplit(".", 1)[-1].lower()
                name = f"jawa_{r['sha256'][:12]}.{ext}"
                (d / name).write_bytes(read(r["member"]))
                w.writerow([name, label, r["group"], r["sha256"], r["member"]])
                ok += 1
            summary[label] = ok
            n_total += ok
    print(summary)
    print(f"Selesai: {n_total} gambar diimpor. Peta grup: {out_csv}")


if __name__ == "__main__":
    main()
