"""Expand labeled training videos from already-approved male speakers' Bilibili space lists.

Stages (each resumable):
  candidates : read discover/space_<mid>.json (bili_space_list.py --pages 1) for review_items mids,
               filter bad/English/foreign titles + durations, skip videos already used/cached,
               score by topic priority, write discover/expand_candidates.json
  probe      : subtitle availability probe via yt-dlp (ai-zh required); writes discover/expand_probed.json
               and leaves raw/<bvid>.ai-zh.srt for hits.
  build      : (separate script prepare_clauses.py handles cutting; see run_expand.py)

Usage: python test/expand_approved.py candidates --max-per-speaker 5
       python test/expand_approved.py probe --workers 6
"""
import argparse, concurrent.futures as cf, json, os, re, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

import engine_path  # noqa
from engine_path import DATA, REPO
import screen_speakers as ss
import discover_search_speakers as ds

DISC = DATA / "discover"
RAW = DATA / "raw"
CACHE = DATA / "cache"
YT = REPO / ".venv-win" / "Scripts" / "yt-dlp.exe"
COOK = DATA / "bili_cookies.txt"


def used_bvids():
    used = set()
    for p in RAW.glob("*.mp4"):
        used.add(p.stem)
    for p in RAW.glob("*.ai-zh.srt"):
        used.add(p.name.replace(".ai-zh.srt", ""))
    for idx in CACHE.glob("*/index.json"):
        try:
            for r in json.loads(idx.read_text(encoding="utf-8")):
                used.add(Path(r["file"]).stem.rsplit("_", 1)[0])
        except Exception:
            pass
    for d in ("video_train100", "video_train", "video_eval", "video_eval_male"):
        sp = DATA / d / "score.json"
        if sp.is_file():
            try:
                for t in json.loads(sp.read_text(encoding="utf-8"))["takes"]:
                    used.add(Path(t["file"]).stem.rsplit("_", 1)[0])
            except Exception:
                pass
    return used


def stage_candidates(args):
    items = json.loads((DISC / "review_items.json").read_text(encoding="utf-8"))
    mids = {str(i["mid"]): i for i in items}
    used = used_bvids()
    cands = []
    stats = defaultdict(int)
    for mid, it in mids.items():
        sp = DISC / f"space_{mid}.json"
        if not sp.is_file():
            stats["no_space"] += 1; continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        vids = []
        for v in data.get("items", []):
            bv, title = v.get("bvid"), v.get("title") or ""
            try:
                dur = float(str(v.get("duration", "0")).replace(":", "."))
            except Exception:
                dur = 0.0
            # "mm:ss" or seconds: normalise
            s = str(v.get("duration", "0"))
            if ":" in s:
                parts = [int(x) for x in s.split(":")]
                dur = parts[-1] + (parts[-2] * 60 if len(parts) > 1 else 0) + (parts[-3] * 3600 if len(parts) > 2 else 0)
            if not bv or bv in used:
                stats["used_or_dup"] += 1; continue
            if dur < 45 or dur > 750:
                stats["duration"] += 1; continue
            if ds.BAD.search(title) or ss.EN_BAD.search(title) or ss.FOREIGN_BAD.search(title) or ss.META_BAD.search(title):
                stats["title_bad"] += 1; continue
            score = 2 if ss.TOPIC_HI.search(title) else (1 if re.search(r"口播|干货|分享|知识|观点|解说|揭秘|真相|为什么|如何|怎么", title) else 0)
            if score == 0:
                stats["low_topic"] += 1; continue
            dur_score = abs(dur - 180.0)
            vids.append({"bvid": bv, "title": title, "duration": dur, "score": score, "dur_score": dur_score})
        vids.sort(key=lambda v: (-v["score"], v["dur_score"]))
        for v in vids[: args.max_per_speaker]:
            cands.append({"mid": mid, "author": it.get("author", ""), "role": it.get("role", ""), **v})
    cands.sort(key=lambda c: (c["role"] != "train", -c["score"], float(c["mid"])))
    out = DISC / "expand_candidates.json"
    out.write_text(json.dumps({"count": len(cands), "candidates": cands, "stats": dict(stats)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"candidates={len(cands)} stats={dict(stats)} -> {out}", flush=True)
    by = defaultdict(int)
    for c in cands: by[c["mid"]] += 1
    print(f"speakers with candidates: {len(by)}", flush=True)


def probe_one(bvid):
    srt = RAW / f"{bvid}.ai-zh.srt"
    if srt.is_file() and srt.stat().st_size > 100:
        return bvid, True, "cached"
    try:
        r = subprocess.run(
            [str(YT), "--cookies", str(COOK), "--skip-download", "--write-subs", "--sub-langs", "ai-zh",
             "--sub-format", "srt", "-o", str(RAW / bvid), f"https://www.bilibili.com/video/{bvid}"],
            capture_output=True, text=True, timeout=90, encoding="utf-8", errors="ignore")
    except Exception as exc:
        return bvid, False, f"timeout/{type(exc).__name__}"
    if srt.is_file() and srt.stat().st_size > 100:
        return bvid, True, "ok"
    # try zh-Hans / zh-CN fallback
    try:
        subprocess.run([str(YT), "--cookies", str(COOK), "--skip-download", "--write-subs", "--sub-langs", "zh-Hans,zh-CN,zh",
                        "--sub-format", "srt", "-o", str(RAW / bvid), f"https://www.bilibili.com/video/{bvid}"],
                       capture_output=True, text=True, timeout=90, encoding="utf-8", errors="ignore")
    except Exception:
        pass
    for lg in ("zh-Hans", "zh-CN", "zh"):
        alt = RAW / f"{bvid}.{lg}.srt"
        if alt.is_file() and alt.stat().st_size > 100:
            alt.replace(srt + ".tmp")
            (RAW / f"{bvid}.ai-zh.srt").write_bytes((srt + ".tmp").read_bytes())
            (srt + ".tmp").unlink(missing_ok=True)
            return bvid, True, "ok-fallback"
    return bvid, False, "no_sub"


def stage_probe(args):
    cand_path = DISC / "expand_candidates.json"
    cands = json.loads(cand_path.read_text(encoding="utf-8"))["candidates"]
    done_p = DISC / "expand_probed.json"
    done = {}
    if done_p.is_file():
        done = {r["bvid"]: r for r in json.loads(done_p.read_text(encoding="utf-8")).get("items", [])}
    todo = [c for c in cands if c["bvid"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"probe todo={len(todo)} already={len(done)}", flush=True)
    t0 = time.time()
    items = list(done.values())
    hits = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(probe_one, c["bvid"]): c for c in todo}
        for k, f in enumerate(cf.as_completed(futs), 1):
            c = futs[f]
            bvid, ok, note = f.result()
            rec = {**c, "has_sub": bool(ok), "probe": note}
            done[bvid] = rec; items.append(rec); hits += int(ok)
            if k % 10 == 0 or k == len(todo):
                print(f"probed {k}/{len(todo)} hits={hits} ({time.time()-t0:.0f}s)", flush=True)
                done_p.write_text(json.dumps({"total": len(items), "hits": sum(1 for r in items if r["has_sub"]), "items": items},
                                             ensure_ascii=False, indent=2), encoding="utf-8")
    done_p.write_text(json.dumps({"total": len(items), "hits": sum(1 for r in items if r["has_sub"]), "items": items},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"probe done hits={sum(1 for r in items if r['has_sub'])}/{len(items)}", flush=True)


def main():
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("candidates"); a.add_argument("--max-per-speaker", type=int, default=5)
    b = sub.add_parser("probe"); b.add_argument("--workers", type=int, default=6); b.add_argument("--limit", type=int, default=0)
    args = cli.parse_args()
    if args.cmd == "candidates":
        stage_candidates(args)
    else:
        stage_probe(args)


if __name__ == "__main__":
    main()
