"""Audio-aligned clip preparation (VAD boundary snapping + visibility filtering).

Labeled clips: subtitle lines refined by audio VAD + speaking-rate checks, grouped into whole-line clips.
Unlabeled clips (no subtitle): clip boundaries follow VAD speech runs; text stays empty.
"""
import argparse, json, multiprocessing as mp, shutil, subprocess, time
import cv2
import numpy as np
from pathlib import Path

import engine_path  # noqa
from engine_path import DATA
import audio_align as aa
import av_sync
import mouth_quality
import prepare_clips as pc

PARTS = DATA / "parts_aligned"
RAW = DATA / "raw"
YT = pc.YT
COOKIES = DATA / "bili_cookies.txt"


def get_audio(bvid):
    m4a = RAW / f"{bvid}.m4a"
    if m4a.is_file() and m4a.stat().st_size > 20000:
        return m4a
    for attempt in range(2):
        subprocess.run(
            [str(YT), "--cookies", str(COOKIES), "-f", "30216/30232", "-o", str(m4a), "--no-part",
             "https://www.bilibili.com/video/" + bvid],
            check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        if m4a.is_file() and m4a.stat().st_size > 20000:
            return m4a
        time.sleep(2 + attempt * 3)
    return None


def ensure_media(bvid):
    srt = RAW / f"{bvid}.ai-zh.srt"
    video = RAW / f"{bvid}.mp4"
    if not video.is_file() or video.stat().st_size < 10000:
        for attempt in range(2):
            subprocess.run(
                [str(YT), "--cookies", str(COOKIES), "https://www.bilibili.com/video/" + bvid,
                 "-f", "30064/30032/bestvideo[ext=mp4]", "-o", str(video), "--no-part",
                 "--retries", "4", "--fragment-retries", "4", "--socket-timeout", "30"],
                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
            if video.is_file() and video.stat().st_size >= 10000:
                break
            time.sleep(3 + attempt * 4)
    if not video.is_file() or video.stat().st_size < 10000:
        return None
    audio = get_audio(bvid)
    return video, (srt if srt.is_file() else None), audio


def gate_window(curve, ws, we):
    tr, mo, ac, mu, vi = pc.window_stats(curve, ws, we)
    return tr >= 0.95 and mo >= 3.5 and ac >= 0.45 and mu == 0.0 and vi >= 0.85


def choose_audio_clips(segs, curve, max_clips=12, max_sec=14.0):
    clips = []
    i = 0
    while i < len(segs) and len(clips) < max_clips:
        s, e = segs[i]
        j = i + 1
        while j < len(segs) and segs[j][0] - e <= 0.5 and segs[j][1] - s <= max_sec:
            e = segs[j][1]
            j += 1
        ws = max(0.0, s - 0.10)
        we = e + 0.12
        if we - ws >= 2.4 and gate_window(curve, ws, we):
            clips.append((ws, we, ""))
            i = j
        else:
            i += 1
    return clips


def choose_labeled_clips(refined_lines, curve, max_clips=12, max_sec=14.0, max_chars=64):
    """Group consecutive subtitle lines into multi-sentence clips (<= max_sec, <= max_chars)."""
    clips = []
    i = 0
    while i < len(refined_lines) and len(clips) < max_clips:
        s, e, han = refined_lines[i]
        j = i + 1
        while j < len(refined_lines):
            s2, e2, h2 = refined_lines[j]
            if s2 - e > 0.60 or e2 - s > max_sec or len(han) + len(h2) > max_chars:
                break
            e = e2
            han = han + h2
            j += 1
        ws = max(0.0, s - 0.10)
        we = e + 0.12
        if 2.4 <= we - ws <= min(15.0, max_sec + 0.5) and gate_window(curve, ws, we):
            clips.append((ws, we, han))
            i = j
        else:
            i += 1
    return clips


def scan_video_fast(video, interval=0.6, max_samples=220):
    tracker = pc.MouthTracker()
    det = cv2.FaceDetectorYN.create(str(pc.CHECKPOINTS / "yunet.onnx"), "", (320, 320), 0.80, 0.3)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    nfr = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    dur = nfr / fps if fps else 0.0
    if dur <= 1.0:
        dur = 1.0
    times = np.arange(0.3, dur, interval)
    if len(times) > max_samples:
        times = times[np.linspace(0, len(times) - 1, max_samples).astype(int)]
    curve = []
    prev = None
    prev_hist = None
    single = cuts = 0
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        scale = min(480.0 / max(h, w), 1.0)
        small = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = det.detect(small)
        nfaces = 0 if faces is None else len(faces)
        hist = cv2.calcHist([frame], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        cv2.normalize(hist, hist)
        if prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.5:
            cuts += 1
        prev_hist = hist
        mouth = tracker.track(frame) if nfaces == 1 else None
        visible = False
        if mouth is not None:
            mm = mouth_quality.mouth_vis_metrics(frame, (faces[0][4:14] / scale).reshape(5, 2))
            visible = True if mm is None else mm["visible"]
            single += 1
        motion = pc.mouth_motion(prev, mouth) if (mouth is not None and prev is not None) else 0.0
        curve.append((t, mouth is not None, motion, nfaces > 1, visible))
        prev = mouth
    cap.release()
    n = len(curve)
    return fps, curve, single / n if n else 0.0, cuts / (dur / 60.0) if dur > 0 else 99.0, dur


def worker(task):
    bvid, out_root, max_clips, no_filter, labeled_only = task
    part = PARTS / bvid
    part.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    media = ensure_media(bvid)
    if media is None:
        return bvid, {"rejected": True, "reason": "media"}, "NO_MEDIA", round(time.time() - t0, 1)
    video, srt, audio = media
    fps, curve, face_frac, cuts, dur = scan_video_fast(video)
    vis_vals = [vi for t, ok, mo, mu, vi in curve if ok]
    vis_frac = sum(vis_vals) / len(vis_vals) if vis_vals else 0.0
    profile = f"face={face_frac:.0%} cuts/min={cuts:.1f} vis={vis_frac:.0%} dur={dur:.0f}s"
    if not no_filter and not (face_frac >= 0.85 and cuts <= 2.0 and vis_frac >= 0.80):
        return bvid, {"rejected": True, "profile": profile}, "REJECT", round(time.time() - t0, 1)
    if audio is None:
        return bvid, {"rejected": True, "profile": profile, "reason": "no_audio"}, "NO_AUDIO", round(time.time() - t0, 1)
    wav = aa.load_audio(audio)
    segs = aa.segments(wav)
    sp = av_sync.speech_stats(wav, dur)
    sync = av_sync.av_sync(curve, wav)
    profile = profile + f" sp={sp['speech_frac']:.2f} lag={sync['best_lag']:.2f} r={sync['zero_r']:.2f}"
    if sp["speech_frac"] < 0.15 or sp["speech_segs"] < 3 or (abs(sync["best_lag"]) > 0.50 and sync["best_r"] >= 0.20):
        return bvid, {"rejected": True, "profile": profile, "reason": "av"}, "REJECT-AV", round(time.time() - t0, 1)
    labeled = False
    clips = []
    if srt is not None:
        refined = aa.refine_lines(pc.parse_srt(srt), segs)
        clips = choose_labeled_clips(refined, curve, max_clips)
        labeled = len(clips) > 0
    if not labeled and labeled_only:
        return bvid, {"rejected": True, "profile": profile, "reason": "no_labeled_clips"}, "REJECT-NOLABEL", round(time.time() - t0, 1)
    if not labeled:
        clips = choose_audio_clips(segs, curve, max_clips, max_sec=14.0)
    takes = []
    for k, (ws, we, text) in enumerate(clips, 1):
        name = f"{bvid}_{k:02d}.mp4"
        pc.cut(video, ws, we, part / name)
        takes.append({"file": name, "text": text, "start": round(ws, 2), "end": round(we, 2)})
    manifest = {"bvid": bvid, "profile": profile, "labeled": labeled, "purpose": "evaluation-only", "takes": takes}
    (part / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tag = "OK" if labeled else "OK-UNLABELED"
    return bvid, manifest, f"{tag} {len(takes)} clips", round(time.time() - t0, 1)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("bvids", nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--max-clips", type=int, default=12)
    cli.add_argument("--no-filter-bvids", nargs="*", default=[])
    cli.add_argument("--allow-unlabeled", action="store_true", help="默认必须有字幕：没有可用字幕的视频直接过滤")
    args = cli.parse_args()
    labeled_only = not args.allow_unlabeled
    args.out.mkdir(parents=True, exist_ok=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for bvid in args.bvids:
        media = ensure_media(bvid)
        print(f"[download] {bvid} {'ok' if media else 'FAILED'} ({time.time()-t0:.0f}s)", flush=True)
    tasks = [(b, str(args.out), args.max_clips, b in set(args.no_filter_bvids), labeled_only) for b in args.bvids]
    results = []
    with mp.Pool(args.jobs) as pool:
        for res in pool.imap_unordered(worker, tasks):
            results.append(res)
            print(f"[worker] {res[0]} {res[2]} {str((res[1] or {}).get('profile', ''))} ({res[3]}s)", flush=True)
    manifest_path = args.out / "score.json"
    existing = []
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8")).get("takes", [])
    seen = {t["file"] for t in existing}
    added = 0
    summary = []
    for bvid, man, status, secs in results:
        if not man or man.get("rejected"):
            summary.append({"bvid": bvid, "status": status, "profile": (man or {}).get("profile"), "secs": secs})
            continue
        part = PARTS / bvid
        for t in man["takes"]:
            src = part / t["file"]
            dst = args.out / t["file"]
            if src.is_file() and not dst.is_file():
                shutil.move(str(src), str(dst))
            if t["file"] not in seen:
                existing.append({"file": t["file"], "text": t["text"]})
                seen.add(t["file"])
                added += 1
        summary.append({"bvid": bvid, "status": status, "profile": man.get("profile"),
                        "labeled": man.get("labeled"), "takes": len(man["takes"]), "secs": secs})
    manifest_path.write_text(json.dumps({"purpose": "evaluation-only", "takes": existing}, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATA / "logs" / f"aligned_{args.out.name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"MERGED +{added} takes -> {manifest_path} total={len(existing)}", flush=True)


if __name__ == "__main__":
    main()
