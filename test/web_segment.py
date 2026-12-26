"""Visual-only sentence segmentation on aligned mouth frames (25 fps, [T,96,96] uint8).

The CNVSR recognizer is a single-short-utterance model (attention decoder emits EOS once,
reader caps at 450 frames / 15 s). For a multi-sentence recording we must split at pauses
in mouth motion BEFORE recognition: quiet frames with no visible lip activity = sentence gap.
"""
import numpy as np

FPS = 25.0


def _smooth(x, k=5):
    x = np.asarray(x, dtype=np.float32)
    if len(x) < k:
        return x
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")[: len(x)]


def motion_curve(mouth):
    """Mean abs frame-to-frame change inside the central mouth ROI (len T-1)."""
    g = mouth[:, 24:80, 18:78].astype(np.float32)
    if len(g) < 2:
        return np.zeros(0, dtype=np.float32)
    d = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))
    return _smooth(d)


def _runs(mask):
    out = []
    s = None
    for i, v in enumerate(mask.tolist()):
        if v and s is None:
            s = i
        elif not v and s is not None:
            out.append((s, i))
            s = None
    if s is not None:
        out.append((s, len(mask)))
    return out


def segment_mouth(mouth, fps=FPS, min_pause=0.32, min_burst=0.18, min_len=0.9, max_len=7.5, max_segments=8):
    """Return list of (start_frame, end_frame) for speech sentences (visual pauses split)."""
    T = int(len(mouth))
    if T < 8:
        return [(0, T)]
    sm = motion_curve(mouth)
    if not len(sm):
        return [(0, T)]
    med = float(np.median(sm))
    p75 = float(np.percentile(sm, 75))
    if med < 0.5:
        return [(0, T)]
    # quiet frame = motion well below the speech-level median (real videos have
    # compression noise ~1-2, hence the absolute floor 0.55)
    thr = max(0.55, min(0.30 * med, 0.45 * p75))
    act = sm > thr
    raw = [(a, b + 1) for a, b in _runs(act)]
    gap = int(round(min_pause * fps))
    merged = []
    for a, b in raw:
        if merged and a - merged[-1][1] < gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    bl = int(round(min_burst * fps))
    merged = [(a, b) for a, b in merged if b - a >= bl]
    if not merged:
        return [(0, T)]
    pad = int(round(0.09 * fps))
    segs = [(max(0, a - pad), min(T, b + pad)) for a, b in merged]
    out = []
    for a, b in segs:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    ml = int(round(min_len * fps))
    out = [(a, b) for a, b in out if b - a >= ml]
    if not out:
        return [(0, T)]
    # split overly long segments at quietest local motion valley
    mx = int(round(max_len * fps))
    res = []
    for a, b in out:
        while b - a > mx:
            need = int(round(min_len * fps / 2))
            lo = a + need
            hi = b - need
            if hi <= lo:
                break
            i0 = max(0, lo - 1)
            i1 = min(len(sm) - 1, hi - 2)
            if i1 <= i0:
                mid = (a + b) // 2
            else:
                mid = i0 + 1 + int(np.argmin(sm[i0:i1 + 1]))
            if mid <= a + need:
                mid = (a + b) // 2
            res.append((a, mid))
            a = mid
        res.append((a, b))
    res.sort()
    while len(res) > max_segments:
        gaps = [(res[i + 1][0] - res[i][1], i) for i in range(len(res) - 1)]
        _, i = min(gaps)
        res[i] = (res[i][0], res[i + 1][1])
        del res[i + 1]
    return res


def segments_from_curve(sm, T, fps=FPS, min_pause=0.24, min_burst=0.16, min_len=0.8, max_len=7.5, max_segments=8):
    """Same splitting logic but from a precomputed motion curve (len ~T-1)."""
    sm = np.asarray(sm, dtype=np.float32)
    if T < 8 or len(sm) < 4:
        return [(0, T)]
    med = float(np.median(sm)); p75 = float(np.percentile(sm, 75))
    if med < 0.5:
        return [(0, T)]
    thr = max(0.55, min(0.30 * med, 0.45 * p75))
    raw = [(a, b + 1) for a, b in _runs(sm > thr)]
    gap = int(round(min_pause * fps)); merged = []
    for a, b in raw:
        if merged and a - merged[-1][1] < gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    bl = int(round(min_burst * fps))
    merged = [(a, b) for a, b in merged if b - a >= bl]
    if not merged:
        return [(0, T)]
    pad = int(round(0.09 * fps))
    segs = [(max(0, a - pad), min(T, b + pad)) for a, b in merged]
    out = []
    for a, b in segs:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    ml = int(round(min_len * fps))
    out = [(a, b) for a, b in out if b - a >= ml]
    if not out:
        return [(0, T)]
    mx = int(round(max_len * fps)); res = []
    for a, b in out:
        while b - a > mx:
            need = int(round(min_len * fps / 2)); lo = a + need; hi = b - need
            if hi <= lo:
                break
            i0 = max(0, lo - 1); i1 = min(len(sm) - 1, hi - 2)
            if i1 <= i0:
                mid = (a + b) // 2
            else:
                mid = i0 + 1 + int(np.argmin(sm[i0:i1 + 1]))
            if mid <= a + need:
                mid = (a + b) // 2
            res.append((a, mid)); a = mid
        res.append((a, b))
    res.sort()
    while len(res) > max_segments:
        _, i = min((res[i + 1][0] - res[i][1], i) for i in range(len(res) - 1))
        res[i] = (res[i][0], res[i + 1][1]); del res[i + 1]
    return res


def raw_motion_curve(video_path, fps=FPS):
    """Mouth ROI frame-diff from raw browser frames (no landmark temporal smoothing, so
    a real pause stays flat and can be detected). Returns curve on 25 fps grid."""
    import cv2
    from vision import CHECKPOINTS
    det = cv2.FaceDetectorYN.create(str(CHECKPOINTS / "yunet.onnx"), "", (320, 320), 0.80, 0.3)
    cap = cv2.VideoCapture(str(video_path))
    vf = cap.get(cv2.CAP_PROP_FPS) or 25.0
    prev = None; ts = []; vals = []; i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        sc = min(320.0 / max(h, w), 1.0)
        small = cv2.resize(frame, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
        det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = det.detect(small)
        cur = None
        if faces is not None and len(faces) == 1:
            pts = (faces[0][4:14] / sc).reshape(5, 2)
            c = (pts[3] + pts[4]) / 2
            eyed = float(np.linalg.norm(pts[1] - pts[0]))
            if eyed > 10:
                side = max(36, int(round(eyed * 2.2)))
                x0 = int(round(c[0] - side / 2)); y0 = int(round(c[1] - side / 2))
                x1, y1 = x0 + side, y0 + side
                if x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h:
                    g = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                    cur = cv2.resize(g, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None and cur is not None:
            ts.append(i / vf); vals.append(float(np.abs(cur - prev).mean()))
        prev = cur
        i += 1
    cap.release()
    if len(ts) < 3:
        return np.zeros(0, dtype=np.float32)
    tend = i / vf
    grid = np.arange(1, max(2, int(round(tend * fps))) + 1, dtype=np.float32) / fps
    v = np.interp(grid, np.asarray(ts, np.float32), np.asarray(vals, np.float32), left=0.0, right=0.0)
    return _smooth(v)
