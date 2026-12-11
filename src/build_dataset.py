"""
Tahap 2: Split STRATIFIED lebih dulu (train/val/test), baru prapemrosesan -> data/processed/.
Augmentasi TIDAK dilakukan di sini; dilakukan on-the-fly hanya pada train (lihat dataset.py),
sehingga tidak ada data leakage.

Struktur masukan:
  data/raw/public/<kelas>/*.(jpg|png)   <- dataset publik (Hanacaraka Kaggle), nama folder = CLASSES
  data/raw/own/<kelas>/own_<penulis>_*.jpg  <- hasil collect_data.py

Opsi --holdout-subject NAMA: seluruh data mandiri milik NAMA masuk TEST (uji generalisasi ke penulis baru;
lebih ketat & jujur daripada split acak karena sampel satu sesi mirip satu sama lain).
"""
import argparse
import shutil
from pathlib import Path

import cv2
import pandas as pd

from config import CLASSES, MANIFEST, PROC_DIR, RAW_DIR, ROOT, SEED
from preprocessing import preprocess_roi

EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def split_group(g, val_r, test_r):
    """Split per (kelas, dataset). Gambar dengan 'group' sama (duplikat/mirip) SELALU satu split."""
    n = len(g)
    n_test = max(1, round(n * test_r)) if (test_r > 0 and n >= 3) else 0
    n_val = max(1, round(n * val_r)) if (val_r > 0 and n >= 3) else 0
    if n - n_test - n_val < 1:
        n_test = n_val = 0
    gids = g["group"].drop_duplicates().sample(frac=1, random_state=SEED).tolist()
    size = g.groupby("group").size()
    assign, ct, cv = {}, 0, 0
    for gid in gids:
        if ct < n_test:
            assign[gid] = "test"; ct += size[gid]
        elif cv < n_val:
            assign[gid] = "val"; cv += size[gid]
        else:
            assign[gid] = "train"
    sp = g["group"].map(assign)
    return {k: g[sp == k] for k in ("train", "val", "test")}


def dataset_name(source, filename):
    if source == "own":
        return "own"
    return "jawa" if filename.startswith("jawa_") else "hanacaraka"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--holdout-subject", default=None)
    args = ap.parse_args()

    gmap = {}
    gcsv = RAW_DIR / "jawa_groups.csv"
    if gcsv.exists():
        gmap = dict(pd.read_csv(gcsv)[["filename", "group"]].itertuples(index=False, name=None))
    rows = []
    for source in ("public", "own"):
        for c in CLASSES:
            for p in sorted((RAW_DIR / source / c).glob("*")):
                if p.suffix.lower() in EXT:
                    ds = dataset_name(source, p.name)
                    rows.append({"label": c, "source": ds, "raw_path": str(p),
                                 "group": gmap.get(p.name, f"f_{ds}_{p.name}")})
        known = {c for c in CLASSES}
        for d in (RAW_DIR / source).glob("*"):
            if d.is_dir() and d.name not in known:
                print(f"[WARN] folder '{d.name}' di raw/{source} bukan nama kelas valid -> diabaikan")
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("data/raw kosong. Isi dulu dataset publik & mandiri (lihat data/README_dataset.md).")

    parts = {"train": [], "val": [], "test": []}
    for (label, source), g in df.groupby(["label", "source"]):
        if source == "own" and args.holdout_subject:
            mask = g.raw_path.map(lambda p: Path(p).name.startswith(f"own_{args.holdout_subject.lower()}_"))
            parts["test"].append(g[mask])
            sp = split_group(g[~mask], args.val, 0.0)
        else:
            sp = split_group(g, args.val, args.test)
        for k in parts:
            if k in sp:
                parts[k].append(sp[k])
    manifest = pd.concat([d.assign(split=k) for k, lst in parts.items() for d in lst], ignore_index=True)

    if PROC_DIR.exists():
        shutil.rmtree(PROC_DIR)
    out_rows, skipped, counter = [], 0, 0
    for r in manifest.itertuples():
        img = cv2.imread(r.raw_path, cv2.IMREAD_COLOR)
        if img is None:
            skipped += 1
            continue
        proc, _ = preprocess_roi(img, auto_polarity=(r.source != "own"))
        if proc is None:
            skipped += 1
            continue
        d = PROC_DIR / r.split / r.label
        d.mkdir(parents=True, exist_ok=True)
        counter += 1
        out = d / f"{r.source[:3]}_{counter:06d}.png"       # prefix han_/jaw_/own_
        cv2.imwrite(str(out), proc)
        out_rows.append({"split": r.split, "label": r.label, "source": r.source,
                         "raw_path": Path(r.raw_path).relative_to(ROOT).as_posix(),
                         "processed_path": out.relative_to(ROOT).as_posix()})

    final = pd.DataFrame(out_rows)
    final.to_csv(MANIFEST, index=False)
    stats = final.pivot_table(index="label", columns=["split", "source"], values="raw_path",
                              aggfunc="count", fill_value=0).reindex(CLASSES)
    stats.to_csv(MANIFEST.parent / "split_stats.csv")
    print(stats.to_string())
    print(f"\nTotal diproses: {len(final)} | dilewati (tak terbaca/kosong): {skipped}")
    own_min = final[final.source == "own"].groupby("label").size().reindex(CLASSES).fillna(0)
    low = own_min[own_min < 30]
    if len(low):
        print(f"[PERINGATAN] kelas dengan data mandiri < 30 sampel: {list(low.index)}")


if __name__ == "__main__":
    main()
