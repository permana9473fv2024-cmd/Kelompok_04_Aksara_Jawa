import time
import cv2

def ukur(api, mjpg, detik=5):
    cap = cv2.VideoCapture(0, api)
    if not cap.isOpened():
        return None
    if mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    for _ in range(10):
        cap.read()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < detik:
        ok, _ = cap.read()
        if ok:
            n += 1
    dt = time.perf_counter() - t0
    cap.release()
    time.sleep(0.5)
    return n / dt

for nama, api in (("auto", cv2.CAP_ANY), ("dshow", cv2.CAP_DSHOW), ("msmf", cv2.CAP_MSMF)):
    for mjpg in (False, True):
        r = ukur(api, mjpg)
        teks = "gagal" if r is None else f"{r:.1f} FPS"
        print(f"{nama:6s} mjpg={mjpg!s:5s} -> {teks}")
