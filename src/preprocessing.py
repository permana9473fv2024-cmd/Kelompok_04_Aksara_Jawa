"""
Tahap 1 pipeline: Isolasi ROI & prapemrosesan citra.

Alur:  ROI (kotak panduan) -> grayscale -> CLAHE -> Gaussian blur -> adaptive thresholding
       -> morfologi (open/close) -> buang noise (connected components) -> crop goresan
       -> center + resize -> normalisasi ketebalan goresan (skeletonize + dilasi).
Frame kamera mentah TIDAK PERNAH langsung masuk model.
"""
import cv2
import numpy as np
from skimage.morphology import skeletonize

from config import IMG_SIZE

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_K3 = np.ones((3, 3), np.uint8)


# ----------------------------------------------------------------- ROI
def guide_box(frame_shape, ratio=0.55):
    """Kotak ROI persegi di tengah layar. Return (x0, y0, x1, y1)."""
    h, w = frame_shape[:2]
    s = int(min(h, w) * ratio)
    x0, y0 = (w - s) // 2, (h - s) // 2
    return x0, y0, x0 + s, y0 + s


def crop_roi(frame, box):
    x0, y0, x1, y1 = box
    return frame[y0:y1, x0:x1]


# ----------------------------------------------------------------- binarisasi
def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def binarize(gray, method="adaptive", use_clahe=True):
    """Return citra biner: goresan = 255, latar = 0.
    method: 'adaptive' (metode utama, tahan bayangan) atau 'otsu' (pembanding/ablation)."""
    h, w = gray.shape[:2]
    if use_clahe:
        gray = _CLAHE.apply(gray)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if method == "adaptive":
        block = max(11, int(min(h, w) / 8)) | 1      # harus ganjil
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, block, 10)
    elif method == "otsu":
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        raise ValueError(f"method tidak dikenal: {method}")
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, _K3)    # buang bintik
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, _K3)   # sambung goresan putus tipis
    return bw


def clean_components(bw, min_area_ratio=0.002, border_ratio=0.02):
    """Buang komponen kecil (noise) dan tepi ROI (garis kertas/bayangan tepi)."""
    h, w = bw.shape
    bw = bw.copy()
    m = int(border_ratio * min(h, w))
    if m > 0:
        bw[:m, :] = 0; bw[-m:, :] = 0; bw[:, :m] = 0; bw[:, -m:] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= max(8, min_area_ratio * h * w)
    keep[0] = False  # label 0 = latar
    return (keep[labels] * 255).astype(np.uint8)


# ----------------------------------------------------------------- normalisasi glyph
def center_glyph(bw, size=IMG_SIZE, pad_ratio=0.12):
    """Crop bounding box semua goresan, jadikan persegi, beri margin, resize."""
    ys, xs = np.where(bw > 0)
    crop = bw[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    side = max(h, w)
    canvas = np.zeros((side, side), np.uint8)
    oy, ox = (side - h) // 2, (side - w) // 2
    canvas[oy:oy + h, ox:ox + w] = crop
    pad = max(1, int(side * pad_ratio))
    canvas = cv2.copyMakeBorder(canvas, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def normalize_stroke(img, dilate_iter=2):
    """Skeletonize lalu dilasi tetap -> ketebalan goresan seragam (spidol vs pulpen vs dataset publik)."""
    skel = skeletonize(img > 100)
    return cv2.dilate((skel * 255).astype(np.uint8), _K3, iterations=dilate_iter)


# ----------------------------------------------------------------- fungsi utama
def preprocess_roi(img, method="adaptive", use_clahe=True, normalize=True,
                   auto_polarity=False, min_ink_ratio=0.004):
    """
    Return (processed, bw_clean).
      processed : uint8 IMG_SIZE x IMG_SIZE (goresan putih di latar hitam) atau None bila ROI kosong.
      bw_clean  : biner ukuran ROI (untuk tampilan debug).
    auto_polarity=True hanya untuk dataset publik (bisa berlatar gelap). JANGAN dipakai di kamera.
    """
    gray = to_gray(img)
    if min(gray.shape[:2]) < IMG_SIZE:  # gambar dataset kecil (mis. 28x28) -> perbesar
        s = IMG_SIZE / min(gray.shape[:2])
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    if auto_polarity and gray.mean() < 110:
        gray = 255 - gray
    bw = clean_components(binarize(gray, method, use_clahe))
    if (bw > 0).mean() < min_ink_ratio:
        return None, bw
    out = center_glyph(bw)
    if normalize:
        out = normalize_stroke(out)
    return out, bw
