"""
Tahap 5: Evaluasi kuantitatif + uji kondisi ekstrem.

  python src/evaluate.py                      # evaluasi semua models/*_best.pth pada data TEST
  python src/evaluate.py --robust             # + uji ketahanan 8 skenario (model terbaik)

Keluaran di results/: <model>_confusion_matrix.png, <model>_report.csv, <model>_error_analysis.txt,
                     test_comparison.csv, robustness_<model>.csv
"""
import argparse
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader

from config import CLASSES, MANIFEST, MODELS_DIR, NUM_CLASSES, RESULTS_DIR, ROOT, SEED, SIMILAR_PAIRS
from dataset import AksaraDataset
from models import load_checkpoint
from preprocessing import preprocess_roi


def to_tensor(img):
    return torch.from_numpy(img).float().div(255.0).sub(0.5).div(0.5)[None, None]


@torch.inference_mode()
def predict_all(model, ds, device):
    ys, ps = [], []
    for x, y in DataLoader(ds, 128):
        ps.append(model(x.to(device)).argmax(1).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def plot_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(CLASSES, rotation=90)
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya"); ax.set_title(title)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def error_analysis(cm, path):
    pairs = [(cm[i, j], CLASSES[i], CLASSES[j]) for i in range(NUM_CLASSES)
             for j in range(NUM_CLASSES) if i != j and cm[i, j] > 0]
    pairs.sort(reverse=True)
    lines = ["10 kesalahan terbanyak (sebenarnya -> prediksi : jumlah)"]
    lines += [f"  {a} -> {b} : {n}" for n, a, b in pairs[:10]]
    lines.append("\nPasangan aksara mirip (saling tertukar):")
    for a, b in SIMILAR_PAIRS:
        i, j = CLASSES.index(a), CLASSES.index(b)
        lines.append(f"  {a}<->{b}: {a}->{b}={cm[i, j]}, {b}->{a}={cm[j, i]}")
    path.write_text("\n".join(lines), encoding="utf-8"); print("\n".join(lines))


# ------------------------------------------------------------ skenario ekstrem (pada citra MENTAH)
def _bg(img):
    return tuple(int(v) for v in np.median(img.reshape(-1, 3), axis=0))

def sc_normal(img, rng): return img
def sc_dim(img, rng): return cv2.convertScaleAbs(img, alpha=0.35)
def sc_shadow(img, rng):
    g = np.linspace(1.0, 0.3, img.shape[1], dtype=np.float32)[None, :, None]
    return np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)
def sc_blur(img, rng): return cv2.GaussianBlur(img, (9, 9), 0)
def sc_rotate(img, rng):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), float(rng.choice([-25, 25])), 1.0)
    return cv2.warpAffine(img, M, (w, h), borderValue=_bg(img))
def sc_far(img, rng):
    h, w = img.shape[:2]
    small = cv2.resize(img, None, fx=0.5, fy=0.5)
    canvas = np.full_like(img, _bg(img))
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return canvas
def sc_noise(img, rng):
    return np.clip(img + rng.normal(0, 25, img.shape), 0, 255).astype(np.uint8)
def sc_clutter(img, rng):
    out = img.copy(); h, w = out.shape[:2]
    for _ in range(4):
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, max(2, int(.12 * h)))))
        p2 = (int(rng.integers(0, w)), int(rng.integers(0, max(2, int(.12 * h)))))
        cv2.line(out, p1, p2, (40, 40, 40), int(rng.integers(2, 5)))
    return out

SCENARIOS = {"normal": sc_normal, "cahaya_redup": sc_dim, "bayangan_gradien": sc_shadow,
             "buram": sc_blur, "miring_25deg": sc_rotate, "jarak_jauh": sc_far,
             "noise_kamera": sc_noise, "objek_asing_di_tepi": sc_clutter}


@torch.inference_mode()
def robustness(model, device, name):
    man = pd.read_csv(MANIFEST)
    man = man[man.split == "test"].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    imgs = [cv2.imread(str(ROOT / p)) for p in man.raw_path]
    if any(im is None for im in imgs):
        raise SystemExit("Gambar mentah tidak terbaca. Jalankan python src/build_dataset.py dulu.")
    labels = man.label.map(CLASSES.index).values
    rows = []
    for sc, fn in SCENARIOS.items():
        pert = [fn(im, rng) for im in imgs]
        for method in ("adaptive", "otsu"):
            xs, idx = [], []
            for i, (im, src) in enumerate(zip(pert, man.source)):
                proc, _ = preprocess_roi(im, method=method, auto_polarity=(src != "own"))
                if proc is not None:
                    xs.append(to_tensor(proc)); idx.append(i)
            correct = 0
            if xs:
                pred = model(torch.cat(xs).to(device)).argmax(1).cpu().numpy()
                correct = int((pred == labels[idx]).sum())
            rows.append(dict(skenario=sc, prapemrosesan=method, n=len(imgs), akurasi=round(correct / len(imgs), 4),
                             roi_kosong=len(imgs) - len(xs)))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / f"robustness_{name}.csv", index=False)
    print("\nUji ketahanan (adaptive threshold vs Otsu global):")
    print(df.pivot(index="skenario", columns="prapemrosesan", values="akurasi").to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, help="mis. models/custom_best.pth")
    ap.add_argument("--split", default="test")
    ap.add_argument("--robust", action="store_true")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    device = torch.device("cpu")
    paths = args.models or sorted(str(p) for p in MODELS_DIR.glob("*_best.pth"))
    ds = AksaraDataset(args.split)
    src = np.array(ds.sources())
    summary, best_name, best_f1 = [], None, -1
    for p in paths:
        model, ck = load_checkpoint(p, device)
        name = ck["name"]
        y, pr = predict_all(model, ds, device)
        P, R, F1, _ = precision_recall_fscore_support(y, pr, average="macro", zero_division=0)
        acc = accuracy_score(y, pr)
        cm = confusion_matrix(y, pr, labels=range(NUM_CLASSES))
        rep = classification_report(y, pr, labels=range(NUM_CLASSES), target_names=CLASSES,
                                    output_dict=True, zero_division=0)
        pd.DataFrame(rep).T.to_csv(RESULTS_DIR / f"{name}_report.csv")
        plot_cm(cm, f"Confusion Matrix - {name} ({args.split})", RESULTS_DIR / f"{name}_confusion_matrix.png")
        print(f"\n===== {name} =====  acc={acc:.4f} P={P:.4f} R={R:.4f} F1={F1:.4f}")
        error_analysis(cm, RESULTS_DIR / f"{name}_error_analysis.txt")
        row = dict(model=name, accuracy=acc, precision_macro=P, recall_macro=R, f1_macro=F1)
        for s in sorted(set(src)):
            m = src == s
            if m.any():
                row[f"acc_{s}"] = float((y[m] == pr[m]).mean())
        summary.append(row)
        if F1 > best_f1:
            best_f1, best_name, best_model = F1, name, model
    pd.DataFrame(summary).round(4).to_csv(RESULTS_DIR / "test_comparison.csv", index=False)
    print("\n", pd.DataFrame(summary).round(4).to_string(index=False))
    if args.robust:
        print(f"\nUji ketahanan memakai model terbaik: {best_name}")
        robustness(best_model, device, best_name)


if __name__ == "__main__":
    main()
