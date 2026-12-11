"""
Demo tambahan: membaca beberapa aksara sekaligus (kiri ke kanan) dengan model 1 aksara yang sama.
  python src/app_multi.py
Tiap aksara dipisahkan lewat connected components, lalu diklasifikasikan satu per satu.
Beri jarak yang jelas antar aksara. Q = keluar.
"""
import argparse
import time
from collections import deque

import cv2
import numpy as np
import torch

from config import CLASSES, MODELS_DIR
from models import load_checkpoint
from preprocessing import binarize, center_glyph, clean_components, normalize_stroke, to_gray


def segment(bw, gap):
    """Return daftar (x0, y0, x1, y1, mask) urut kiri ke kanan.
    Goresan yang tumpang tindih atau berjarak <= gap piksel secara horizontal dianggap satu aksara."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    groups = []                                              # [x0, x1, [id komponen]]
    h, w = bw.shape
    m = int(0.02 * min(h, w)) + 2

    def edge(i):                                             # menempel tepi: tepi kertas, garis, jari
        x, y, cw, ch = stats[i, :4]
        return x <= m or y <= m or x + cw >= w - m or y + ch >= h - m

    for i in sorted((i for i in range(1, n) if not edge(i)), key=lambda i: stats[i, 0]):
        x0, x1 = stats[i, 0], stats[i, 0] + stats[i, 2]
        if groups and x0 - groups[-1][1] <= gap:
            groups[-1][1] = max(groups[-1][1], x1)
            groups[-1][2].append(i)
        else:
            groups.append([x0, x1, [i]])
    out = []
    for x0, x1, ids in groups:
        mask = (np.isin(labels, ids) * 255).astype(np.uint8)
        ys = np.where(mask > 0)[0]
        y0, y1 = ys.min(), ys.max() + 1
        if y1 - y0 >= 0.15 * bw.shape[0]:                    # abaikan coretan kecil
            out.append((int(x0), int(y0), int(x1), int(y1), mask))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODELS_DIR / "best_model.pth"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--gap", type=float, default=0.06, help="jarak gabung goresan (rasio tinggi kotak)")
    ap.add_argument("--conf", type=float, default=0.60)
    args = ap.parse_args()

    model, _ = load_checkpoint(args.model)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Kamera tidak terbaca. Coba --camera 1")
    history, fps, t_prev = [], 0.0, time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        bx0, bx1 = int(w * 0.05), int(w * 0.95)
        by0, by1 = int(h * 0.22), int(h * 0.78)
        bw = clean_components(binarize(to_gray(frame[by0:by1, bx0:bx1])))
        chars = segment(bw, int(args.gap * (by1 - by0)))[:4]
        if len(chars) != len(history):                       # jumlah aksara berubah -> reset smoothing
            history = [deque(maxlen=5) for _ in chars]

        vis, word = frame.copy(), []
        if chars:
            x = np.stack([normalize_stroke(center_glyph(c[4])) for c in chars])
            x = torch.from_numpy(x).float().div(255.0).sub(0.5).div(0.5).unsqueeze(1)
            with torch.inference_mode():
                probs = torch.softmax(model(x), 1).numpy()
            for (x0, y0, x1, y1, _), p, buf in zip(chars, probs, history):
                buf.append(p)
                mean = np.mean(buf, axis=0)
                i = int(mean.argmax())
                name = CLASSES[i].upper() if mean[i] >= args.conf else "?"
                word.append(name)
                cv2.rectangle(vis, (bx0 + x0, by0 + y0), (bx0 + x1, by0 + y1), (255, 200, 0), 2)
                cv2.putText(vis, f"{name} {mean[i] * 100:.0f}%", (bx0 + x0, by0 + y0 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        cv2.rectangle(vis, (bx0, by0), (bx1, by1), (0, 255, 0), 2)
        cv2.putText(vis, " ".join(word) or "Tulis aksara di dalam kotak", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(vis, f"FPS: {fps:.1f}", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.imshow("Multi Aksara", vis)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
