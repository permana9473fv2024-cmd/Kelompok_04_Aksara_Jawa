"""
Perekaman DATASET MANDIRI dari webcam (minimal 30 sampel/kelas, target 40-50).
Jalankan:  python src/collect_data.py --subject andi
Tombol: SPASI=simpan | N=kelas berikut | P=kelas sebelumnya | U=batalkan simpan terakhir | Q=keluar
Variasikan: pulpen/spidol, posisi kertas, pencahayaan, jarak, dan penulis (kedua anggota kelompok).
Frame TIDAK di-mirror, karena aksara asimetris.
"""
import argparse
import time

import cv2

from config import CLASSES, RAW_DIR
from preprocessing import crop_roi, guide_box, preprocess_roi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True, help="nama penulis (tanpa spasi/underscore)")
    ap.add_argument("--target", type=int, default=50)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    subject = args.subject.replace("_", "").replace(" ", "").lower()

    for c in CLASSES:
        (RAW_DIR / "own" / c).mkdir(parents=True, exist_ok=True)

    def count(c):
        return len(list((RAW_DIR / "own" / c).glob(f"own_{subject}_*.jpg")))

    cap = cv2.VideoCapture(args.camera)
    ci, saved, msg = 0, [], ""
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        box = guide_box(frame.shape)
        roi = crop_roi(frame, box)
        proc, bw = preprocess_roi(roi)
        cls = CLASSES[ci]
        n = count(cls)

        vis = frame.copy()
        cv2.rectangle(vis, box[:2], box[2:], (0, 255, 0) if n >= args.target else (0, 200, 255), 2)
        cv2.putText(vis, f"Kelas: {cls.upper()}  [{n}/{args.target}]", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(vis, "SPASI=simpan N/P=kelas U=undo Q=keluar", (10, vis.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if msg:
            cv2.putText(vis, msg, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if proc is not None:  # pratinjau hasil prapemrosesan di pojok kanan atas
            prev = cv2.cvtColor(cv2.resize(proc, (128, 128)), cv2.COLOR_GRAY2BGR)
            vis[10:138, vis.shape[1] - 138:vis.shape[1] - 10] = prev
        cv2.imshow("Kumpulkan Data Aksara", vis)

        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k == ord("n"):
            ci, msg = (ci + 1) % len(CLASSES), ""
        elif k == ord("p"):
            ci, msg = (ci - 1) % len(CLASSES), ""
        elif k == ord("u") and saved:
            saved.pop().unlink(missing_ok=True)
            msg = "dibatalkan"
        elif k == 32:
            if proc is None:
                msg = "ROI kosong - tulis aksara dulu!"
            else:
                path = RAW_DIR / "own" / cls / f"own_{subject}_{cls}_{int(time.time() * 1000)}.jpg"
                cv2.imwrite(str(path), roi)          # simpan ROI mentah (berwarna) agar prapemrosesan bisa diulang
                saved.append(path)
                msg = ""
    cap.release()
    cv2.destroyAllWindows()
    print({c: count(c) for c in CLASSES})


if __name__ == "__main__":
    main()
