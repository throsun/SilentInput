import cv2
import numpy as np
from vision import CHECKPOINTS
REF = np.array([[102.07, 94.27], [156.36, 93.58], [129.00, 135.90], [129.31, 157.82]], dtype=np.float32)
MOUTH = (129.31, 157.82)
SMOOTH = 6


def _detect(detector, bgr):
    h, w = bgr.shape[:2]
    scale = min(640 / max(h, w), 1)
    small = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = detector.detect(small)
    if faces is None or len(faces) != 1:
        return None
    eyes_l, eyes_r, nose, lip_l, lip_r = faces[0][4:14].reshape(5, 2) / scale
    mouth = (lip_l + lip_r) * 0.5
    return np.array([eyes_l, eyes_r, nose, mouth], dtype=np.float32)


def _fill_smooth(points):
    n = len(points)
    valid = [i for i, p in enumerate(points) if p is not None]
    if not valid:
        return None
    filled = np.zeros((n, 4, 2), np.float32)
    for i in range(n):
        if points[i] is not None:
            filled[i] = points[i]
        else:
            lo = max([v for v in valid if v <= i], default=valid[0])
            hi = min([v for v in valid if v >= i], default=valid[-1])
            filled[i] = points[lo] if lo == hi else (1 - (i - lo) / (hi - lo)) * points[lo] + ((i - lo) / (hi - lo)) * points[hi]
    smoothed = np.zeros_like(filled)
    for i in range(n):
        lo, hi = max(0, i - SMOOTH), min(n, i + SMOOTH + 1)
        smoothed[i] = filled[lo:hi].mean(axis=0)
    return smoothed


def mouth_frames(frames_bgr, fps):
    detector = cv2.FaceDetectorYN.create(str(CHECKPOINTS / "yunet.onnx"), "", (320, 320), 0.80, 0.3)
    points = [_detect(detector, f) for f in frames_bgr]
    smoothed = _fill_smooth(points)
    if smoothed is None:
        return []
    out = []
    cx, cy = MOUTH
    x0, y0 = int(round(cx - 48)), int(round(cy - 48))
    for i, frame in enumerate(frames_bgr):
        matrix, _ = cv2.estimateAffinePartial2D(smoothed[i], REF, method=cv2.LMEDS)
        if matrix is None:
            continue
        aligned = cv2.warpAffine(frame, matrix, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        crop = gray[y0:y0 + 96, x0:x0 + 96]
        if crop.shape == (96, 96):
            out.append((i / fps, crop))
    return out


def read_video_mouth(path):
    import vision
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    samples = mouth_frames(frames, fps)
    if len(samples) < 2:
        raise ValueError("no face tracked")
    return vision.resample(samples)
