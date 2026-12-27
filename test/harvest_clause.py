"""Harvest clause clips cut into parts_clause/<bvid>/ into a cache-ready dataset folder.

Selects up to --max-per-video clauses per speaker (evenly spaced) to keep training feasible.
Incremental: tracks harvested bvids in <out>/harvest_state.json.
Usage: python test/harvest_clause.py --out video_train_clause --max-per-video 24
"""
import argparse, json, shutil
from pathlib import Path

import numpy as np

import engine_path  # noqa
from engine_path import DATA

PARTS = DATA / "parts_clause"


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", default="video_train_clause")
    cli.add_argument("--max-per-video", type=int, default=24)
    args = cli.parse_args()
    out = DATA / args.out
    out.mkdir(parents=True, exist_ok=True)
    state_p = out / "harvest_state.json"
    state = json.loads(state_p.read_text(encoding="utf-8")) if state_p.is_file() else {"done": [], "takes": []}
    done = set(state["done"])
    takes = state["takes"]
    seen = {t["file"] for t in takes}
    added_v = added_c = 0
    for man_p in sorted(PARTS.glob("*/manifest.json")):
        try:
            man = json.loads(man_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        bvid = man.get("bvid") or man_p.parent.name
        if bvid in done:
            continue
        part = man_p.parent
        valid = [t for t in man.get("takes", []) if (part / t["file"]).is_file() and (t.get("text") or "").strip()]
        if not valid:
            continue
        if len(valid) > args.max_per_video:
            idx = sorted(set(np.linspace(0, len(valid) - 1, args.max_per_video).round().astype(int).tolist()))
            valid = [valid[i] for i in idx]
        for t in valid:
            if t["file"] in seen:
                continue
            shutil.copy2(str(part / t["file"]), str(out / t["file"]))
            takes.append({"file": t["file"], "text": t["text"]})
            seen.add(t["file"]); added_c += 1
        done.add(bvid); added_v += 1
    state["done"] = sorted(done); state["takes"] = takes
    state_p.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "score.json").write_text(json.dumps({"purpose": "clause-level", "takes": takes}, ensure_ascii=False, indent=2), encoding="utf-8")
    chars = sum(len(t["text"]) for t in takes)
    print(f"harvest: +{added_v} videos +{added_c} clauses -> total {len(done)} videos {len(takes)} clauses {chars} chars", flush=True)


if __name__ == "__main__":
    main()
