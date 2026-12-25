"""Audio-visual sync & speech-presence checks.

Correlates mouth-motion envelope (from scan_video curve) with audio RMS envelope over
candidate lags. Dubbed / mismatched / silent videos show low zero-lag correlation or a
large best lag, and VAD speech fraction separates "not actually speaking" videos.
"""
import numpy as np

import audio_align as aa


def motion_series(curve, grid_t):
    ts = np.array([c[0] for c in curve if c[1]], dtype=np.float32)
    ms = np.array([c[2] if c[4] else 0.0 for c in curve if c[1]], dtype=np.float32)
    if len(ts) < 2:
        return np.zeros(len(grid_t), dtype=np.float32)
    return np.interp(grid_t, ts, ms).astype(np.float32)


def rms_series(wav, grid_t):
    rms = aa.rms_envelope(wav)
    t_r = np.arange(len(rms), dtype=np.float32) * aa.HOP
    return np.interp(grid_t, t_r, rms).astype(np.float32)


def _norm(x):
    x = x - x.mean()
    s = float(x.std())
    return x / s if s > 1e-6 else x * 0.0


def av_sync(curve, wav, grid=10.0, max_lag=1.5):
    dur = min(curve[-1][0] if curve else 0.0, len(wav) / aa.SR)
    if dur < 1.0:
        return {"best_lag": 0.0, "best_r": 0.0, "zero_r": 0.0}
    t = np.arange(0.0, dur, 1.0 / grid, dtype=np.float32)
    m = _norm(motion_series(curve, t))
    a = _norm(rms_series(wav, t))
    if float(m.std()) < 1e-6 or float(a.std()) < 1e-6:
        return {"best_lag": 0.0, "best_r": 0.0, "zero_r": 0.0}
    maxk = int(round(max_lag * grid))
    best_r, best_k = -2.0, 0
    for k in range(-maxk, maxk + 1):
        if k >= 0:
            x, y = m[k:], a[: len(a) - k]
        else:
            x, y = m[:k], a[-k:]
        if len(x) < 20:
            continue
        r = float(np.mean(x * y))
        if r > best_r:
            best_r, best_k = r, k
    return {"best_lag": round(best_k / grid, 2), "best_r": round(best_r, 3),
            "zero_r": round(float(np.mean(m * a)), 3)}


def speech_stats(wav, dur):
    segs = aa.segments(wav)
    speech = sum(b - a for a, b in segs)
    return {"speech_frac": round(speech / max(dur, 0.1), 3), "speech_segs": len(segs),
            "speech_per_min": round(len(segs) / max(dur / 60.0, 0.01), 1)}
