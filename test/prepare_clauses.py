"""Clause-level (逗号/句号级) labeled clip cutting from local raw videos.

Why: the web UI now segments recordings at comma pauses too (short pauses), so the
student must be trained on clause-length clips (one subtitle line each, <= ~5 s),
not only on merged multi-clause / multi-sentence clips.

Input: raw/<bvid>.mp4 + raw/<bvid>.ai-zh.srt + raw/<bvid>.m4a (already local).
Output: <DATA>/video_train_clause/<bvid>_<k>.mp4 + score.json
Usage: python test/prepare_clauses.py --out video_train_clause --jobs 4 [--bvids BV...]
"""
import argparse, json, multiprocessing as mp, shutil, subprocess, time
from pathlib import Path

import numpy as np

import engine_path  # noqa
from engine_path import DATA, REPO
import audio_align as aa
import av_sync
import prepare_aligned as pa
import prepare_clips as pc

PARTS = DATA / "parts_clause"
RAW = DATA / "raw"
COOKIES = DATA / "bili_cookies.txt"
YT = REPO / ".venv-win" / "Scripts" / "yt-dlp.exe"


def clause_clips(refined_lines, curve, max_sec=5.0, max_chars=24):
    """One clip per subtitle line; merge a too-short fragment with the next line if contiguous."""
    clips = []
    i = 0
    while i < len(refined_lines):
        s, e, han = refined_lines[i]
        j = i + 1
        while j < len(refined_lines):
            s2, e2, h2 = refined_lines[j]
            if (e - s) >= 0.75 or s2 - e > 0.35 or e2 - s > max_sec or len(han) + len(h2) > max_chars:
                break
            e = e2; han = han + h2; j += 1
        ws = max(0.0, s - 0.08); we = e + 0.10
        if 0.5 <= we - ws <= max_sec + 0.4 and pa.gate_window(curve, ws, we):
            clips.append((ws, we, han))
            i = j
        else:
            i += 1
    return clips


def worker(task):
    """Audio-VAD + subtitle-line clause cutting (no full-video face scan: keeps many videos feasible)."""
    if isinstance(task, (tuple, list)):
        bvid, raw_dir = task[0], task[1]
        max_clauses = int(task[2]) if len(task) > 2 else 36
    else:
        bvid, raw_dir, max_clauses = task, str(RAW), 36
    raw = Path(raw_dir)
    video = raw / f"{bvid}.mp4"
    srt = raw / f"{bvid}.ai-zh.srt"
    audio = raw / f"{bvid}.m4a"
    if not audio.is_file():
        # 备份视频可能只存了画面，音频按需从 B 站补下（m4a 流 30216/30232）
        try:
            subprocess.run([str(YT), "--cookies", str(COOKIES), "-f", "30216/30232", "--no-part",
                            "-o", str(audio), "https://www.bilibili.com/video/" + bvid],
                           check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        except Exception:
            pass
        if not audio.is_file():
            audio = video
    part = PARTS / bvid
    part.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if not video.is_file() or not srt.is_file():
        return bvid, {"rejected": True, "reason": "missing_media"}, "NO_MEDIA", round(time.time() - t0, 1)
    try:
        wav = aa.load_audio(audio)
    except Exception:
        return bvid, {"rejected": True, "reason": "no_audio"}, "NO_AUDIO", round(time.time() - t0, 1)
    segs = aa.segments(wav)
    refined = aa.refine_lines(pc.parse_srt(srt), segs)
    clips = []
    for s, e, han in refined:
        ws = max(0.0, s - 0.08); we = e + 0.10
        if 0.55 <= we - ws <= 5.4 and 1 <= len(han) <= 24:
            clips.append((ws, we, han))
        if len(clips) >= max_clauses:
            break
    if not clips:
        return bvid, {"rejected": True, "reason": "no_clause_clips"}, "REJECT-NOLABEL", round(time.time() - t0, 1)
    takes = []
    for k, (ws, we, text) in enumerate(clips, 1):
        name = f"{bvid}_{k:02d}.mp4"
        pc.cut(video, ws, we, part / name)
        takes.append({"file": name, "text": text, "start": round(ws, 2), "end": round(we, 2)})
    profile = f"clauses={len(clips)} dur={round(len(wav)/16000, 1)}s"
    manifest = {"bvid": bvid, "profile": profile, "labeled": True, "purpose": "clause-level", "takes": takes}
    (part / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return bvid, manifest, f"OK {len(takes)} clauses", round(time.time() - t0, 1)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", default="video_train_clause")
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--bvids", nargs="*", default=None)
    cli.add_argument("--raw-dir", default=str(RAW), help="素材目录；女生备份可传 raw_female_backup")
    cli.add_argument("--max-clauses", type=int, default=36)
    args = cli.parse_args()
    out = DATA / args.out
    out.mkdir(parents=True, exist_ok=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(args.raw_dir)
    if args.bvids:
        bvids = args.bvids
    elif raw_dir.resolve() != RAW.resolve():
        bvids = sorted(p.stem for p in raw_dir.glob("*.mp4") if (raw_dir / f"{p.stem}.ai-zh.srt").is_file())
    else:
        idx = json.loads((DATA / "cache" / "video_train100" / "index.json").read_text(encoding="utf-8"))
        labeled = {r["file"].split("_")[0] for r in idx if (r.get("text") or "").strip()}
        bvids = sorted(b for b in labeled if (RAW / f"{b}.mp4").is_file() and (RAW / f"{b}.ai-zh.srt").is_file())
    print(f"raw_dir={raw_dir} videos={len(bvids)}", flush=True)
    t0 = time.time()
    results = []
    with mp.Pool(args.jobs) as pool:
        for res in pool.imap_unordered(worker, [(b, str(raw_dir), int(args.max_clauses)) for b in bvids]):
            results.append(res)
            print(f"[clause] {res[0]} {res[2]} {(res[1] or {}).get('profile', '')} ({res[3]}s)", flush=True)
    manifest_path = out / "score.json"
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
            src = part / t["file"]; dst = out / t["file"]
            if src.is_file() and not dst.is_file():
                shutil.move(str(src), str(dst))
            if t["file"] not in seen:
                existing.append({"file": t["file"], "text": t["text"]}); seen.add(t["file"]); added += 1
        summary.append({"bvid": bvid, "status": status, "profile": man.get("profile"), "labeled": True,
                        "takes": len(man["takes"]), "secs": secs})
    manifest_path.write_text(json.dumps({"purpose": "clause-level", "takes": existing}, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATA / "logs" / f"clause_{out.name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"MERGED +{added} clauses -> {manifest_path} total={len(existing)} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
