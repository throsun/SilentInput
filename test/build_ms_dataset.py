"""Build multi-sentence, subtitle-required datasets from cached clip folders.

Rules (user requirement 2026-12-27):
  1. REQUIRED SUBTITLES: clips with empty text (video without usable subtitles) are DROPPED.
  2. MULTI-SENTENCE: consecutive labeled clips of the same video are concatenated into one
     training sample (up to --max-frames / --max-chars), so the student sees multi-sentence
     context instead of isolated single sentences.

Output cache layout matches cache_mouths.py:
  <DATA>/cache/<dst>/<stem>.npy            [T,96,96] uint8
  <DATA>/cache/<dst>/teacher/<stem>.npy    [T,4470] float16 (concatenated teacher log-probs)
  <DATA>/cache/<dst>/index.json
  <DATA>/<dst>/score.json  {"purpose": "multi-sentence-labeled", "takes":[...]}

Usage:
  python test/build_ms_dataset.py --pairs video_train100:video_train_ms video_eval_male:video_eval_male_ms
  python test/build_ms_dataset.py --src video_train --dst video_train_ms_old --max-frames 360 --max-chars 72
"""
import argparse, json, re
from collections import defaultdict
from pathlib import Path

import numpy as np

import engine_path  # noqa
from engine_path import DATA
from cache_mouths import CACHE

NUM_RE = re.compile(r"_(\d+)\.mp4$")


def build_one(src, dst, max_frames=360, max_chars=72, require_label=True, min_clips=1, only_bvids=None):
    src_cache = CACHE / src
    idx_path = src_cache / "index.json"
    if not idx_path.is_file():
        raise SystemExit(f"missing {idx_path}")
    rows = json.loads(idx_path.read_text(encoding="utf-8"))
    out_cache = CACHE / dst
    out_t = out_cache / "teacher"
    out_cache.mkdir(parents=True, exist_ok=True)
    out_t.mkdir(parents=True, exist_ok=True)

    dropped_unlabeled, dropped_missing = [], []
    kept = []
    for r in rows:
        text = (r.get("text") or "").strip()
        if require_label and not text:
            dropped_unlabeled.append(r["file"])
            continue
        npy = r.get("npy") or str(src_cache / f"{Path(r['file']).stem}.npy")
        stem = Path(r["file"]).stem
        tp = r.get("teacher") or str(src_cache / "teacher" / f"{stem}.npy")
        if not Path(npy).is_file() or not Path(tp).is_file():
            dropped_missing.append(r["file"])
            continue
        if only_bvids is not None and stem.rsplit("_", 1)[0] not in only_bvids:
            continue
        kept.append({"file": r["file"], "stem": stem, "npy": npy, "teacher": tp, "text": text})

    by_video = defaultdict(list)
    for r in kept:
        m = NUM_RE.search(r["file"])
        r["num"] = int(m.group(1)) if m else 0
        by_video[r["stem"].rsplit("_", 1)[0]].append(r)

    out_index, out_takes, manifest = [], [], []
    n_multi = n_single = 0
    for video in sorted(by_video):
        items = sorted(by_video[video], key=lambda x: x["num"])
        chunks, cur, prev_num = [], [], None
        def flush():
            if cur:
                chunks.append(list(cur))
                cur.clear()
        for it in items:
            if prev_num is not None and it["num"] != prev_num + 1:
                flush()  # gap in clip numbering: do not join across a missing sentence
            t = np.load(it["npy"], mmap_mode="r").shape[0]
            c = len(cur)
            if cur and (sum(x["frames"] for x in cur) + t > max_frames or sum(len(x["text"]) for x in cur) + len(it["text"]) > max_chars):
                flush()
            cur.append({"npy": it["npy"], "teacher": it["teacher"], "text": it["text"], "frames": int(t), "file": it["file"]})
            prev_num = it["num"]
        flush()
        for k, chunk in enumerate(chunks, 1):
            if len(chunk) < min_clips:
                continue
            stem = f"{video}_ms{k:02d}"
            mouth = np.concatenate([np.load(x["npy"]) for x in chunk], axis=0).astype(np.uint8)
            teacher = np.concatenate([np.load(x["teacher"]).astype(np.float16) for x in chunk], axis=0)
            assert mouth.shape[0] == teacher.shape[0], (stem, mouth.shape, teacher.shape)
            np.save(out_cache / f"{stem}.npy", mouth)
            np.save(out_t / f"{stem}.npy", teacher)
            text = "".join(x["text"] for x in chunk)
            out_index.append({"file": f"{stem}.mp4", "npy": str(out_cache / f"{stem}.npy"),
                              "text": text, "n_sent": len(chunk), "bvid": video,
                              "src": [x["file"] for x in chunk]})
            out_takes.append({"file": f"{stem}.mp4", "text": text})
            manifest.append({"stem": stem, "bvid": video, "n_sent": len(chunk), "frames": int(mouth.shape[0]),
                             "chars": len(text), "src": [x["file"] for x in chunk]})
            if len(chunk) > 1: n_multi += 1
            else: n_single += 1

    (out_cache / "index.json").write_text(json.dumps(out_index, ensure_ascii=False, indent=2), encoding="utf-8")
    dst_dir = DATA / dst
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "score.json").write_text(json.dumps({"purpose": "multi-sentence-labeled", "takes": out_takes},
                                                   ensure_ascii=False, indent=2), encoding="utf-8")
    speakers = {r["bvid"] for r in out_index}
    frames = sum(r["frames"] for r in manifest)
    summary = {
        "src": src, "dst": dst, "max_frames": max_frames, "max_chars": max_chars,
        "source_rows": len(rows), "kept_clips": len(kept), "samples": len(out_index),
        "multi_sentence_samples": n_multi, "single_sentence_samples": n_single,
        "speakers": len(speakers), "total_frames": frames,
        "total_seconds": round(frames / 25.0, 1),
        "avg_sentences_per_sample": round(sum(m["n_sent"] for m in manifest) / max(len(manifest), 1), 2),
        "dropped_unlabeled_clips": len(dropped_unlabeled),
        "dropped_unlabeled_videos": sorted({Path(x).stem.rsplit("_", 1)[0] for x in dropped_unlabeled}),
        "dropped_missing": len(dropped_missing),
        "samples_detail": manifest,
    }
    log_dir = DATA / "logs"; log_dir.mkdir(exist_ok=True)
    (log_dir / f"ms_{dst}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("samples_detail", "dropped_unlabeled_videos")},
                     ensure_ascii=False), flush=True)
    return summary


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--pairs", nargs="*", default=[], help="src:dst pairs")
    cli.add_argument("--src", default=None)
    cli.add_argument("--dst", default=None)
    cli.add_argument("--max-frames", type=int, default=360, help="14.4s @25fps (< teacher 15s / 450 frame cap)")
    cli.add_argument("--max-chars", type=int, default=72)
    cli.add_argument("--min-clips", type=int, default=1)
    cli.add_argument("--allow-unlabeled", action="store_true")
    cli.add_argument("--only-bvids", nargs="*", default=None)
    args = cli.parse_args()
    pairs = [tuple(p.split(":", 1)) for p in args.pairs]
    if args.src:
        pairs.append((args.src, args.dst or f"{args.src}_ms"))
    if not pairs:
        raise SystemExit("nothing to do; pass --pairs or --src/--dst")
    for src, dst in pairs:
        build_one(src, dst, args.max_frames, args.max_chars, not args.allow_unlabeled, args.min_clips,
                  set(args.only_bvids) if args.only_bvids else None)


if __name__ == "__main__":
    main()
