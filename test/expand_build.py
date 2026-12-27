"""Download + clause-cut the subtitled expansion videos probed by expand_approved.py.

Usage: python test/expand_build.py [--tag video_train_clause_expand] [--max-clauses 20] [--workers 4]
"""
import argparse, concurrent.futures as cf, json, subprocess, sys, time
from pathlib import Path

import engine_path  # noqa
from engine_path import DATA, REPO

RAW = DATA / "raw"
YT = REPO / ".venv-win" / "Scripts" / "yt-dlp.exe"
COOK = DATA / "bili_cookies.txt"


def download_one(bvid):
    mp4 = RAW / f"{bvid}.mp4"
    if mp4.is_file() and mp4.stat().st_size > 10000:
        return bvid, True, "cached"
    for attempt in range(2):
        try:
            subprocess.run([str(YT), "--cookies", str(COOK), "-f", "30064/30032/bestvideo[ext=mp4]",
                            "-o", str(mp4), "--no-part", "--retries", "4", "--fragment-retries", "4",
                            "--socket-timeout", "30", f"https://www.bilibili.com/video/{bvid}"],
                           check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=420)
        except Exception:
            pass
        if mp4.is_file() and mp4.stat().st_size > 10000:
            return bvid, True, "downloaded"
        time.sleep(2 + attempt * 3)
    return bvid, False, "failed"


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--probe-json", default=str(DATA / "discover" / "expand_probed.json"))
    cli.add_argument("--out", default="video_train_clause_expand")
    cli.add_argument("--max-clauses", type=int, default=20)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--limit", type=int, default=0)
    args = cli.parse_args()
    probed = json.loads(Path(args.probe_json).read_text(encoding="utf-8"))["items"]
    hits = [r for r in probed if r.get("has_sub")]
    if args.limit:
        hits = hits[: args.limit]
    print(f"hits={len(hits)}", flush=True)
    t0 = time.time(); ok = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_one, r["bvid"]): r for r in hits}
        for k, f in enumerate(cf.as_completed(futs), 1):
            bv, good, note = f.result()
            if good:
                ok.append(bv)
            if k % 10 == 0 or k == len(hits):
                print(f"download {k}/{len(hits)} ok={len(ok)} ({time.time()-t0:.0f}s) last={note}", flush=True)
    print(f"downloaded {len(ok)}/{len(hits)} in {time.time()-t0:.0f}s", flush=True)
    bv_file = DATA / "logs" / f"expand_bvids_{args.out}.txt"
    bv_file.write_text(" ".join(ok), encoding="utf-8")
    # clause cut (srt already present from probe; m4a auto-downloaded inside worker)
    cmd = [sys.executable, "-u", str(Path(__file__).resolve().parent / "prepare_clauses.py"),
           "--bvids", *ok, "--out", args.out, "--jobs", str(args.workers),
           "--max-clauses", str(args.max_clauses)]
    print("RUN", " ".join(cmd[:8]), "...", flush=True)
    subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
