import argparse, json, re, subprocess, time
from pathlib import Path
import engine_path  # noqa
from engine_path import DATA, HERE, REPO
import cv2
import numpy as np
from vision import CHECKPOINTS, MouthTracker
YT = REPO / ".venv-win" / "Scripts" / "yt-dlp.exe"
COOKIES = DATA / "bili_cookies.txt"
RAW = DATA / "raw"
OUT = DATA / "video_eval"
MAX_SECONDS = 14.0; MIN_SECONDS = 3.0; MIN_TRACK = 0.95; MIN_MOTION = 4.0


def fetch(bvid):
    RAW.mkdir(parents=True, exist_ok=True)
    srt = RAW / f"{bvid}.ai-zh.srt"
    if not srt.is_file():
        for _ in range(2):
            subprocess.run([str(YT), "--cookies", str(COOKIES), f"https://www.bilibili.com/video/{bvid}",
                            "--write-subs", "--sub-langs", "ai-zh", "--skip-download", "-o", str(RAW / bvid)],
                           check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
            if srt.is_file(): break
            time.sleep(3)
    if not srt.is_file(): return None
    video = RAW / f"{bvid}.mp4"
    if not video.is_file() or video.stat().st_size < 10000:
        for attempt in range(3):
            subprocess.run([str(YT), "--cookies", str(COOKIES), f"https://www.bilibili.com/video/{bvid}",
                            "-f", "30064/30032/bestvideo[ext=mp4]", "-o", str(video), "--no-part",
                            "--retries", "5", "--fragment-retries", "5", "--socket-timeout", "30"],
                           check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900)
            if video.is_file() and video.stat().st_size >= 10000:
                break
            time.sleep(5 + attempt * 5)
        else:
            print(f"  download failed after retries: {bvid}", flush=True)
            return None
    return video, srt


def parse_srt(path):
    lines = []
    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8").strip()):
        rows = block.strip().splitlines()
        if len(rows) < 3: continue
        m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", rows[1])
        if not m: continue
        g = list(map(int, m.groups()))
        start = g[0]*3600 + g[1]*60 + g[2] + g[3]/1000
        end = g[4]*3600 + g[5]*60 + g[6] + g[7]/1000
        han = re.sub(r"[^一-鿿]", "", "".join(rows[2:]))
        if han: lines.append((start, end, han))
    return lines


def mouth_motion(a, b):
    d = np.abs(a.astype(np.float32) - b.astype(np.float32))
    return float(d[40:78, 18:78].mean())


def scan_video(video, step=6):
    tracker = MouthTracker()
    detector = cv2.FaceDetectorYN.create(str(CHECKPOINTS / "yunet.onnx"), "", (320, 320), 0.80, 0.3)
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    curve = []; prev = None; prev_hist = None; tracked = total = cuts = 0; i = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        if i % step == 0:
            total += 1
            h, w = frame.shape[:2]; scale = min(640 / max(h, w), 1)
            small = cv2.resize(frame, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
            detector.setInputSize((small.shape[1], small.shape[0]))
            _, faces = detector.detect(small); nfaces = 0 if faces is None else len(faces)
            multi = nfaces > 1
            mouth = tracker.track(frame) if nfaces == 1 else None
            visible = False
            if mouth is not None and faces is not None:
                import mouth_quality
                mm = mouth_quality.mouth_vis_metrics(frame, (faces[0][4:14] / scale).reshape(5, 2))
                visible = True if mm is None else mm["visible"]
            hist = cv2.calcHist([frame], [0,1,2], None, [8,8,8], [0,256,0,256,0,256])
            hist = cv2.normalize(hist, hist).flatten()
            if prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.5: cuts += 1
            prev_hist = hist
            if mouth is None:
                curve.append((i/fps, False, 0.0, multi, False)); prev = None
            else:
                tracked += 1
                motion = mouth_motion(prev, mouth) if prev is not None else 0.0
                curve.append((i/fps, True, motion, multi, visible)); prev = mouth
        i += 1
    cap.release(); dur = i / fps
    return fps, curve, (tracked/total if total else 0.0), (cuts/(dur/60) if dur > 0 else 0.0), dur


def window_stats(curve, start, end):
    pts = [(ok, mo, mu, vi) for t, ok, mo, mu, vi in curve if start <= t <= end]
    if not pts: return 0.0, 0.0, 0.0, 0.0, 0.0
    track = sum(ok for ok, _, _, _ in pts) / len(pts)
    moving = [mo for ok, mo, _, _ in pts if ok]
    motion = float(np.mean(moving)) if moving else 0.0
    active = sum(mo >= 3.0 for mo in moving) / len(moving) if moving else 0.0
    multi = sum(mu for _, _, mu, _ in pts) / len(pts)
    vis = sum(vi for _, _, _, vi in pts) / len(pts)
    return track, motion, active, multi, vis


def choose_clips(lines, curve):
    clips = []; used_until = -1.0
    for i, (start, _, _) in enumerate(lines):
        if start < used_until: continue
        end = start; text = ""
        for j in range(i, len(lines)):
            s, e, han = lines[j]
            if e - start > MAX_SECONDS: break
            end = e; text += han
            if end - start >= MIN_SECONDS and len(text) >= 4:
                track, motion, active, multi, vis = window_stats(curve, start, end)
                if track >= MIN_TRACK and motion >= MIN_MOTION and active >= 0.5 and multi == 0.0 and vis >= 0.85 and len(text) <= 60:
                    clips.append((start, end, text)); used_until = end; break
    return clips


def cut(video, start, end, dest):
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    while cap.get(cv2.CAP_PROP_POS_MSEC) < end * 1000:
        ok, frame = cap.read()
        if not ok: break
        writer.write(frame)
    writer.release(); cap.release()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("bvids", nargs="+")
    cli.add_argument("--max-clips", type=int, default=3)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--no-filter", action="store_true")
    args = cli.parse_args()
    if not COOKIES.is_file(): raise SystemExit(f"Missing cookie: {COOKIES}")
    out = args.out; out.mkdir(parents=True, exist_ok=True); takes = []
    for bvid in args.bvids:
        print(f"== {bvid} ==", flush=True)
        got = fetch(bvid)
        if got is None: print("  no ai-zh subtitle, skipped", flush=True); continue
        video, srt = got
        fps, curve, face_frac, cuts, dur = scan_video(video)
        print(f"  profile: face={face_frac:.0%} cuts/min={cuts:.1f} dur={dur:.0f}s", flush=True)
        if not args.no_filter and not (face_frac >= 0.85 and cuts <= 2.0):
            print("  REJECT (not static single-person talking-head)", flush=True); continue
        lines = parse_srt(srt); clips = choose_clips(lines, curve)[: args.max_clips]
        for k, (start, end, text) in enumerate(clips, 1):
            name = f"{bvid}_{k:02d}.mp4"; cut(video, start, end, out / name)
            takes.append({"file": name, "text": text})
            tr, mo, ac, mu, vi = window_stats(curve, start, end)
            print(f"  {name} [{start:.1f}-{end:.1f}s] track={tr:.0%} motion={mo:.1f} ref={text}", flush=True)
    manifest = out / "score.json"
    existing = json.loads(manifest.read_text(encoding="utf-8"))["takes"] if manifest.is_file() else []
    seen = {t["file"] for t in existing}
    existing += [t for t in takes if t["file"] not in seen]
    manifest.write_text(json.dumps({"purpose": "evaluation-only", "takes": existing}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {manifest} ({len(existing)} takes)", flush=True)


if __name__ == "__main__":
    main()
