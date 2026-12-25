"""Audio VAD + subtitle alignment for precise lip-reading clips."""
import subprocess
import numpy as np

SR = 16000
HOP = 0.01
WIN = 0.02

try:
    import imageio_ffmpeg as _iio
    FFMPEG = _iio.get_ffmpeg_exe()
except Exception:  # noqa: BLE001
    FFMPEG = "ffmpeg"


def load_audio(path):
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=900)
    if r.returncode != 0 or len(r.stdout) < 1600:
        raise RuntimeError("audio decode failed")
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def rms_envelope(wav):
    w = int(WIN * SR)
    h = int(HOP * SR)
    nf = max(1, 1 + (len(wav) - w) // h)
    idx = np.arange(w)[None, :] + (np.arange(nf) * h)[:, None]
    rms = np.sqrt((wav[idx] ** 2).mean(1) + 1e-12)
    out = rms.copy()
    for i in range(1, len(rms) - 1):
        out[i] = (rms[i - 1] + rms[i] + rms[i + 1]) / 3.0
    return out


def segments(wav, min_speech=0.10, merge_gap=0.16):
    rms = rms_envelope(wav)
    p20 = float(np.percentile(rms, 20))
    p90 = float(np.percentile(rms, 90))
    if p90 < 0.004:
        return []
    thr = max(p20 * 3.5, p90 * 0.10, 0.0025)
    mask = (rms > thr).astype(np.int8)
    n = len(mask)
    segs = []
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            segs.append([i * HOP, (j + 1) * HOP])
            i = j + 1
        else:
            i += 1
    merged = []
    for a, b in segs:
        if merged and a - merged[-1][1] <= merge_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= min_speech]


def overlap(a, b, segs):
    s = 0.0
    for x, y in segs:
        s += max(0.0, min(b, y) - max(a, x))
    return s


def refine_lines(lines, segs):
    refined = []
    for s, e, han in lines:
        if not han or e <= s:
            continue
        cover = overlap(s, e, segs) / max(e - s, 0.2)
        if cover < 0.40:
            continue
        rel = [(a, b) for a, b in segs if b > s - 0.4 and a < e + 0.4]
        if not rel:
            continue
        ns = rel[0][0] if abs(rel[0][0] - s) <= 0.40 else s
        ne = rel[-1][1] if abs(rel[-1][1] - e) <= 0.40 else e
        if ne - ns < 0.35:
            continue
        rate = len(han) / max(overlap(ns, ne, rel), 0.3)
        if rate < 1.5 or rate > 9.0:
            continue
        refined.append((ns, ne, han))
    refined.sort(key=lambda x: x[0])
    return refined


def group_clips(refined, max_len=12.5, max_chars=55, max_gap=0.60):
    clips = []
    i = 0
    while i < len(refined):
        s, e, han = refined[i]
        j = i + 1
        while j < len(refined):
            s2, e2, h2 = refined[j]
            if s2 - e > max_gap or e2 - s > max_len or len(han) + len(h2) > max_chars:
                break
            e = e2
            han = han + h2
            j += 1
        clips.append((s, e, han))
        i = j
    return clips
