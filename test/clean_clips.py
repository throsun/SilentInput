"""Clean existing clip datasets: drop occluded clips and mis-timed text/duration clips."""
import argparse, json, multiprocessing as mp, shutil
from pathlib import Path

import cv2

import engine_path  # noqa
from engine_path import DATA
import mouth_quality


def check(task):
    folder, row = task
    name = row["file"]
    p = folder / name
    text = row.get("text", "")
    dur = 0.0
    try:
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        dur = float(n) / float(fps) if fps else 0.0
    except Exception:  # noqa: BLE001
        dur = 0.0
    occ, _ = mouth_quality.clip_occlusion(p)
    rate = (len(text) / dur) if dur > 0 else 0.0
    ok = (occ <= 0.15) and (rate <= 8.5) and ((not text) or rate >= 1.2)
    return name, bool(ok), round(float(occ), 3), round(float(rate), 2)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folders", nargs="+", type=Path)
    cli.add_argument("--jobs", type=int, default=6)
    args = cli.parse_args()
    for folder in args.folders:
        mp_path = folder / "score.json"
        if not mp_path.is_file():
            print("skip (no score.json)", folder, flush=True)
            continue
        spec = json.loads(mp_path.read_text(encoding="utf-8"))
        takes = spec["takes"]
        tasks = [(folder, row) for row in takes]
        with mp.Pool(args.jobs) as pool:
            res = pool.map(check, tasks)
        rej = folder / "_rejected"
        rej.mkdir(exist_ok=True)
        keep, dropped = [], []
        for row, (name, ok, occ, rate) in zip(takes, res):
            if ok:
                keep.append(row)
            else:
                dropped.append({"file": name, "occ": occ, "rate": rate})
                src = folder / name
                if src.is_file():
                    shutil.move(str(src), str(rej / name))
        mp_path.write_text(json.dumps({"purpose": spec.get("purpose", "evaluation-only"), "takes": keep},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
        (folder / "_clean_report.json").write_text(
            json.dumps({"total": len(takes), "kept": len(keep), "dropped": len(dropped), "examples_dropped": dropped[:20]},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{folder}: kept {len(keep)}/{len(takes)}, dropped {len(dropped)}", flush=True)
        for d in dropped[:12]:
            print("   drop", d, flush=True)


if __name__ == "__main__":
    main()
