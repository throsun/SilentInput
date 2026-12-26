"""Mouth visibility / occlusion check for lip-reading data quality.

Catches burned-in graphic overlays (comment cards / stickers), masks, and other
non-skin occluders over the mouth using YCrCb skin fraction + near-white fraction
inside a mouth-centred crop. Calibrated on BV1am4y1x7PX_07 (occluded: skin=0.55,
white=0.40) vs clean clips (skin=0.90-0.98, white<=0.006).
"""
import cv2
import numpy as np

SKIN_MIN = 0.60
WHITE_MAX = 0.05
INNER = (slice(20, 90), slice(15, 81))
LIP_ROI = (slice(40, 94), slice(14, 82))
LIP_MIN = 0.04


def mouth_vis_metrics(frame_bgr, pts):
    """pts: (5,2) landmarks [eye_l, eye_r, nose, lip_l, lip_r] in frame coords."""
    if pts is None:
        return None
    pts = np.asarray(pts, dtype=np.float32)
    center = (pts[3] + pts[4]) * 0.5
    eyed = float(np.linalg.norm(pts[1] - pts[0]))
    if eyed < 16:
        return None
    side = max(36, int(round(eyed * 96.0 / 54.0 * 1.15)))
    h, w = frame_bgr.shape[:2]
    x0 = int(round(center[0] - side / 2))
    y0 = int(round(center[1] - side / 2))
    x1, y1 = x0 + side, y0 + side
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA)
    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]
    skin = (Cr >= 133) & (Cr <= 180) & (Cb >= 77) & (Cb <= 135) & (Y > 40)
    b = crop[..., 0].astype(np.int16)
    g = crop[..., 1].astype(np.int16)
    r = crop[..., 2].astype(np.int16)
    white = (b > 190) & (g > 190) & (r > 190) & (np.abs(r - b) < 40)
    lip = (Cr >= 150) & ((Cr.astype(np.int16) - Cb.astype(np.int16)) >= 30) & (Y > 25) & (Y < 210)
    skin_frac = float(skin[INNER].mean())
    white_frac = float(white[INNER].mean())
    lip_frac = float(lip[LIP_ROI].mean())
    visible = bool(skin_frac >= SKIN_MIN and white_frac <= WHITE_MAX and lip_frac >= LIP_MIN)
    return {"visible": visible, "skin": round(skin_frac, 3), "white": round(white_frac, 3), "lip": round(lip_frac, 3)}


def clip_occlusion(path, step=4):
    """Scan a clip file; return fraction of sampled frames with mouth not visible."""
    det = cv2.FaceDetectorYN.create(
        r"C:\git\SilentInput\data\checkpoints\yunet.onnx", "", (320, 320), 0.80, 0.3
    )
    cap = cv2.VideoCapture(str(path))
    i = n = occ = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            h, w = frame.shape[:2]
            sc = min(640 / max(h, w), 1.0)
            small = cv2.resize(frame, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
            det.setInputSize((small.shape[1], small.shape[0]))
            _, faces = det.detect(small)
            if faces is not None and len(faces) == 1:
                n += 1
                pts = (faces[0][4:14] / sc).reshape(5, 2)
                m = mouth_vis_metrics(frame, pts)
                if m is not None and not m["visible"]:
                    occ += 1
        i += 1
    cap.release()
    return (occ / n if n else 1.0), n
