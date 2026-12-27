"""Probe/download ai-zh subtitles for a list of bvids (resumable).

Usage: python test/probe_subtitles.py --in discover/probeok_candidates.json --out discover/probeok_probe.json --workers 6
"""
import argparse, concurrent.futures as cf, json, time
from pathlib import Path
import engine_path  # noqa
from engine_path import DATA
import expand_approved as ea


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--in", dest="inp", type=Path, required=True)
    cli.add_argument("--out", dest="out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    cands = json.loads(args.inp.read_text(encoding="utf-8"))
    done = {}
    if args.out.is_file():
        done = {r["bvid"]: r for r in json.loads(args.out.read_text(encoding="utf-8")).get("items", [])}
    todo = [c for c in cands if c["bvid"] not in done]
    print(f"todo={len(todo)} done={len(done)}", flush=True)
    t0 = time.time(); hits = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(ea.probe_one, c["bvid"]): c for c in todo}
        for k, f in enumerate(cf.as_completed(futs), 1):
            c = futs[f]; bv, ok, note = f.result()
            rec = {**c, "has_sub": bool(ok), "probe": note}
            done[bv] = rec; items = list(done.values())
            if k % 10 == 0 or k == len(todo):
                hits = sum(1 for r in items if r.get("has_sub"))
                print(f"probed {k}/{len(todo)} total_hits={hits} ({time.time()-t0:.0f}s)", flush=True)
                args.out.write_text(json.dumps({"total": len(items), "hits": hits, "items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
    items = list(done.values()); hits = sum(1 for r in items if r.get("has_sub"))
    args.out.write_text(json.dumps({"total": len(items), "hits": hits, "items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"probe done hits={hits}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
