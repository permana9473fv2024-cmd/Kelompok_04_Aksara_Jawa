"""
Aplikasi real-time (v2, dipercepat).
  python src/app_realtime.py --model models/best_model.pth
  python src/app_realtime.py --model models/best_model.pth --backend dshow --mjpg --fps 30 --profile

Perubahan kecepatan dibanding v1:
  1. Kamera dibaca di THREAD terpisah; program utama selalu memakai frame terbaru (tidak menunggu kamera).
  2. --backend dshow + --mjpg: di Windows sering membuka batas 30 FPS (MSMF default sering 15-24 FPS).
  3. FPS dihitung dari frame BARU yang benar-benar diproses (bukan putaran loop), jadi angkanya jujur.
  4. Respons label lebih cepat: smoothing default 5 frame, label tampil setelah 2 frame.
  5. --profile menampilkan ms per tahap (prapemrosesan / model) supaya jelas hambatannya di mana.
Catatan: FPS maksimum dibatasi kamera. Banyak webcam hanya 30 FPS, dan turun ke 15-20 saat ruangan redup.
Frame TIDAK di-mirror (aksara asimetris).
"""
import argparse
import threading
import time
from collections import deque

import cv2
import numpy as np
import torch

from config import CLASSES, IMG_SIZE, MODELS_DIR
from models import load_checkpoint
from preprocessing import crop_roi, guide_box, preprocess_roi


class CameraStream:
    """Membaca kamera terus-menerus di thread sendiri; read() mengembalikan (frame_terbaru, nomor_frame)."""

    def __init__(self, index, backend, width, height, fps, mjpg):
        api = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "auto": cv2.CAP_ANY}[backend]
        self.cap = cv2.VideoCapture(index, api)
        if mjpg:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.lock = threading.Lock()
        self.frame, self.idx, self.stopped = None, 0, False
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _loop(self):
        while not self.stopped:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self.lock:
                self.frame, self.idx = f, self.idx + 1

    def read(self):
        with self.lock:
            return self.frame, self.idx

    def stop(self):
        self.stopped = True
        self.thread.join(timeout=1.0)
        self.cap.release()


def put(img, text, org, color=(0, 255, 0), scale=0.7, thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODELS_DIR / "best_model.pth"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--backend", choices=["auto", "dshow", "msmf"], default="auto")
    ap.add_argument("--mjpg", action="store_true", help="minta format MJPG (sering memungkinkan 30 FPS)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--smooth", type=int, default=5, help="jumlah frame untuk temporal smoothing")
    ap.add_argument("--min-frames", type=int, default=2, help="frame minimum sebelum label ditampilkan")
    ap.add_argument("--conf", type=float, default=0.60, help="ambang confidence; di bawahnya = 'Tidak yakin'")
    ap.add_argument("--roi-ratio", type=float, default=0.55)
    ap.add_argument("--infer-every", type=int, default=1, help="jalankan model tiap N frame (2 = hemat CPU)")
    ap.add_argument("--threads", type=int, default=4, help="thread CPU untuk PyTorch (coba 1/2/4)")
    ap.add_argument("--profile", action="store_true", help="tampilkan waktu per tahap (ms)")
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.threads))
    model, ck = load_checkpoint(args.model)
    print(f"Model: {ck['name']} | val_acc={ck.get('val_acc')} | backend={args.backend} mjpg={args.mjpg}")
    with torch.inference_mode():                       # pemanasan: panggilan pertama selalu lambat
        model(torch.zeros(1, 1, IMG_SIZE, IMG_SIZE))

    cam = CameraStream(args.camera, args.backend, args.width, args.height, args.fps, args.mjpg).start()
    t0 = time.time()
    while cam.read()[0] is None and time.time() - t0 < 5:
        time.sleep(0.01)
    if cam.read()[0] is None:
        print("Kamera tidak terbaca. Coba: --backend dshow  atau  --backend msmf  atau  --camera 1")
        cam.stop()
        return

    buf = deque(maxlen=args.smooth)
    last_idx, n_proc, fps, t_prev = -1, 0, 0.0, time.perf_counter()
    ema_prep = ema_inf = 0.0
    sum_prep = sum_inf = 0.0
    top3, show_dbg, proc = [], True, None
    t_start = time.perf_counter()

    while True:
        frame, idx = cam.read()
        if idx == last_idx:                            # belum ada frame baru dari kamera
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            continue
        last_idx = idx
        n_proc += 1

        box = guide_box(frame.shape, args.roi_ratio)
        a = time.perf_counter()
        proc, bw = preprocess_roi(crop_roi(frame, box))
        b = time.perf_counter()

        label, conf = None, 0.0
        if proc is None:                               # ROI kosong -> idle
            buf.clear()
            top3 = []
        else:
            if n_proc % max(1, args.infer_every) == 0 or not buf:
                x = torch.from_numpy(proc).float().div(255.0).sub(0.5).div(0.5)[None, None]
                with torch.inference_mode():
                    buf.append(torch.softmax(model(x), 1)[0].numpy())
            mean = np.mean(buf, axis=0)                # temporal smoothing
            order = mean.argsort()[::-1][:3]
            top3 = [(CLASSES[i], float(mean[i])) for i in order]
            if len(buf) >= args.min_frames:
                label, conf = top3[0]
        c = time.perf_counter()
        ema_prep = 0.9 * ema_prep + 0.1 * (b - a) * 1000
        ema_inf = 0.9 * ema_inf + 0.1 * (c - b) * 1000
        sum_prep += (b - a) * 1000
        sum_inf += (c - b) * 1000

        vis = frame.copy()
        if proc is None:
            color, status = (0, 200, 255), "Tulis aksara di dalam kotak"
        elif label is None or conf < args.conf:
            color, status = (0, 165, 255), "Tidak yakin..."
        else:
            color, status = (0, 255, 0), f"{label.upper()}  ({conf * 100:.0f}%)"
        cv2.rectangle(vis, box[:2], box[2:], color, 2)
        put(vis, status, (10, 35), color, 0.9, 2)
        for i, (n, p) in enumerate(top3):
            put(vis, f"{i + 1}. {n}: {p * 100:.0f}%", (10, 70 + 25 * i), (255, 255, 255), 0.55, 1)

        now = time.perf_counter()
        inst = 1.0 / max(now - t_prev, 1e-6)           # FPS dari frame baru yang diproses
        fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
        t_prev = now
        put(vis, f"FPS: {fps:.1f}", (10, vis.shape[0] - 15), (255, 255, 0), 0.6, 2)
        if args.profile:
            put(vis, f"prep {ema_prep:.1f}ms  model {ema_inf:.1f}ms", (10, vis.shape[0] - 40),
                (255, 255, 0), 0.5, 1)
        if show_dbg and proc is not None:
            prev = cv2.cvtColor(cv2.resize(proc, (128, 128)), cv2.COLOR_GRAY2BGR)
            vis[10:138, vis.shape[1] - 138:vis.shape[1] - 10] = prev
            put(vis, "input model", (vis.shape[1] - 135, 155), (255, 255, 255), 0.45, 1)
        cv2.imshow("Pengenalan Aksara Jawa Nglegena", vis)

        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k == ord("r"):
            buf.clear()
        elif k == ord("d"):
            show_dbg = not show_dbg
        elif k == ord("s"):
            cv2.imwrite(f"screenshot_{int(time.time())}.png", vis)

    dur = time.perf_counter() - t_start
    cam.stop()
    cv2.destroyAllWindows()
    if n_proc:
        print(f"RINGKASAN: {n_proc} frame dalam {dur:.1f}s -> rata-rata {n_proc / dur:.1f} FPS | "
              f"prapemrosesan {sum_prep / n_proc:.1f} ms | model {sum_inf / n_proc:.1f} ms per frame")


if __name__ == "__main__":
    main()
