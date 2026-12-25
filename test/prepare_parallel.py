"""并行版 prepare_clips：先串行下载字幕+视频，再多进程扫描/切片，最后合并 manifest。

- 每个视频写入独立 part 目录（DATA/parts/<bvid>/manifest.json），避免并发写 score.json 的竞态；
- 合并阶段把 part 里的 clip 移到目标目录并追加到 score.json（按文件名去重）；
- 视频级/frame 级过滤与 prepare_clips.py 完全一致（复用同一批函数）。
用法：python test/prepare_parallel.py BV... --out C:/.../video_train --jobs 4 --max-clips 40
       python test/prepare_parallel.py BV... --out C:/.../video_eval --jobs 4 --no-filter-bvids BV197UWzZE3j
"""
import argparse, json, multiprocessing as mp, shutil, sys, time
from pathlib import Path

import engine_path  # noqa
from engine_path import DATA
import prepare_clips as pc

PARTS = DATA / "parts"


def worker(task):
    bvid, out_root, max_clips, no_filter = task
    part = PARTS / bvid
    part.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    got = pc.fetch(bvid)
    if got is None:
        return bvid, None, "no-subtitle-or-download", round(time.time() - t0, 1)
    video, srt = got
    fps, curve, face_frac, cuts, dur = pc.scan_video(video)
    profile = f"face={face_frac:.0%} cuts/min={cuts:.1f} dur={dur:.0f}s"
    if not no_filter and not (face_frac >= 0.85 and cuts <= 2.0):
        return bvid, {"rejected": True, "profile": profile}, "REJECT", round(time.time() - t0, 1)
    lines = pc.parse_srt(srt)
    clips = pc.choose_clips(lines, curve)[: max_clips]
    takes = []
    for k, (start, end, text) in enumerate(clips, 1):
        name = f"{bvid}_{k:02d}.mp4"
        pc.cut(video, start, end, part / name)
        takes.append({"file": name, "text": text, "start": round(start, 2), "end": round(end, 2)})
    manifest = {"bvid": bvid, "profile": profile, "purpose": "evaluation-only", "takes": takes}
    (part / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return bvid, manifest, f"OK {len(takes)} clips", round(time.time() - t0, 1)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("bvids", nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--max-clips", type=int, default=40)
    cli.add_argument("--no-filter-bvids", nargs="*", default=[], help="这些 BV 跳过视频级静态口播过滤（只做逐段过滤）")
    cli.add_argument("--download-only", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # Phase 1: 串行下载，避免并发触发 B 站 412
    t0 = time.time()
    ready = []
    for bvid in args.bvids:
        got = pc.fetch(bvid)
        ok = got is not None
        print(f"[download] {bvid} {'ok' if ok else 'FAILED/MISSING'} ({time.time()-t0:.0f}s)", flush=True)
        if ok:
            ready.append(bvid)
    if args.download_only:
        print(f"download-only done: {len(ready)}/{len(args.bvids)}", flush=True)
        return
    # Phase 2: 并行扫描切片
    tasks = [(b, str(args.out), args.max_clips, b in set(args.no_filter_bvids)) for b in ready]
    results = []
    if args.jobs <= 1:
        for t in tasks:
            results.append(worker(t)); print(worker_repr(results[-1]), flush=True)
    else:
        with mp.Pool(args.jobs) as pool:
            for res in pool.imap_unordered(worker, tasks):
                results.append(res); print(worker_repr(res), flush=True)
    # Phase 3: 合并
    manifest_path = args.out / "score.json"
    existing = []
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8")).get("takes", [])
    seen = {t["file"] for t in existing}
    added = 0; summary = []
    for bvid, man, status, secs in results:
        if not man or man.get("rejected"):
            summary.append({"bvid": bvid, "status": status, "profile": (man or {}).get("profile"), "secs": secs})
            continue
        part = PARTS / bvid
        for t in man["takes"]:
            src = part / t["file"]; dst = args.out / t["file"]
            if not dst.is_file():
                shutil.move(str(src), str(dst))
            if t["file"] not in seen:
                existing.append({"file": t["file"], "text": t["text"]}); seen.add(t["file"]); added += 1
        summary.append({"bvid": bvid, "status": status, "profile": man["profile"], "takes": len(man["takes"]), "secs": secs})
    manifest_path.write_text(json.dumps({"purpose": "evaluation-only", "takes": existing}, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATA / "logs" / f"parallel_{args.out.name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"MERGED +{added} takes -> {manifest_path} total={len(existing)}", flush=True)


def worker_repr(res):
    bvid, man, status, secs = res
    prof = (man or {}).get("profile", "")
    return f"[worker] {bvid} {status} {prof} ({secs}s)"


if __name__ == "__main__":
    main()
