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
    return _smooth(d, 3)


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


def segment_mouth(mouth, fps=FPS, min_pause=0.14, min_burst=0.12, min_len=0.5, max_len=5.0, max_segments=16):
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
    thr = max(0.50, min(0.44 * med, 0.56 * p75))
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


def segments_from_curve(sm, T, fps=FPS, min_pause=0.14, min_burst=0.12, min_len=0.5, max_len=5.0, max_segments=16):
    """Same splitting logic but from a precomputed motion curve (len ~T-1)."""
    sm = np.asarray(sm, dtype=np.float32)
    if T < 8 or len(sm) < 4:
        return [(0, T)]
    med = float(np.median(sm)); p75 = float(np.percentile(sm, 75))
    if med < 0.5:
        return [(0, T)]
    thr = max(0.50, min(0.44 * med, 0.56 * p75))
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
    return _smooth(v, 3)


def _split_by_valley(sm, a, b, min_len_f, max_len_f):
    res = []
    while b - a > max_len_f:
        need = max(1, int(round(min_len_f * 0.5)))
        lo = a + need; hi = b - need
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
    return res


def _clause_segments(sm, T, fps=FPS, min_pause=0.08, long_pause=0.28, min_burst=0.12, min_len=0.8, max_len=4.5, max_segments=16):
    """Shared clause-level segmentation from a motion curve (comma pauses split too)."""
    sm = np.asarray(sm, dtype=np.float32)
    if T < 8 or len(sm) < 4:
        return [(0, T)]
    med = float(np.median(sm)); p75 = float(np.percentile(sm, 75))
    if med < 0.3:
        return [(0, T)]
    thr = max(0.35, min(0.42 * med, 0.55 * p75))
    runs = [(a, b + 1) for a, b in _runs(sm > thr)]
    pf = max(1, int(round(min_pause * fps))); lf = max(pf + 1, int(round(long_pause * fps)))
    ml = int(round(min_len * fps)); mx = int(round(max_len * fps)); pad = max(1, int(round(0.04 * fps)))
    bl = max(1, int(round(min_burst * fps)))
    groups = []; cur = None
    for a, b in runs:
        if b - a < 2:
            continue
        if cur is None:
            cur = [a, b]; continue
        gap = a - cur[1]; dur = cur[1] - cur[0]
        if gap >= lf or (gap >= pf and dur >= ml) or (b - cur[0] > mx and gap >= 2):
            groups.append(tuple(cur)); cur = [a, b]
        else:
            cur[1] = b
    if cur is not None:
        groups.append(tuple(cur))
    if not groups:
        return [(0, T)]
    merged = []
    for a, b in groups:
        if b - a < bl and merged and a - merged[-1][1] <= lf:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b)); continue
        merged.append((a, b))
    outg = []; i = 0; short_f = max(bl, int(ml * 0.4))
    while i < len(merged):
        a, b = merged[i]
        if b - a < short_f and i + 1 < len(merged) and merged[i + 1][0] - b <= lf:
            outg.append((a, merged[i + 1][1])); i += 2; continue
        outg.append((a, b)); i += 1
    segs = [(max(0, a - pad), min(T, b + pad)) for a, b in outg]
    res = []
    for a, b in segs:
        if res and a < res[-1][1]:
            a = res[-1][1]  # 不去合并相邻片段（避免把刚切开的逗号停顿又并回去），只裁掉重叠
        if b > a:
            res.append((a, b))
    final = []
    for a, b in res:
        final.extend(_split_by_valley(sm, a, b, ml, mx))
    min_keep = int(round(max(0.3, min_burst * 2) * fps))
    final = [(a, b) for a, b in final if b - a >= min_keep] or [(0, T)]
    while len(final) > max_segments:
        _, i = min((final[i + 1][0] - final[i][1], i) for i in range(len(final) - 1))
        final[i] = (final[i][0], final[i + 1][1]); del final[i + 1]
    return final


def segment_mouth(mouth, fps=FPS, min_pause=0.08, long_pause=0.28, min_burst=0.12, min_len=0.8, max_len=4.5, max_segments=16):
    T = int(len(mouth))
    if T < 8:
        return [(0, T)]
    return _clause_segments(motion_curve(mouth), T, fps, min_pause, long_pause, min_burst, min_len, max_len, max_segments)


def segments_from_curve(sm, T, fps=FPS, min_pause=0.08, long_pause=0.28, min_burst=0.12, min_len=0.8, max_len=4.5, max_segments=16):
    return _clause_segments(sm, T, fps, min_pause, long_pause, min_burst, min_len, max_len, max_segments)
