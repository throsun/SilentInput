"""Attach precise subtitle text to cached clip rows using audio-aligned clip boundaries."""
import json
from pathlib import Path

from engine_path import DATA
from prepare_clips import parse_srt


def main():
    name = "video_train100"
    idx_path = DATA / "cache" / name / "index.json"
    rows = json.loads(idx_path.read_text(encoding="utf-8"))
    parts = DATA / "parts_aligned"
    raw = DATA / "raw"
    times = {}
    for m in parts.glob("*/manifest.json"):
        for t in json.loads(m.read_text(encoding="utf-8")).get("takes", []):
            times[t["file"]] = (t.get("start"), t.get("end"))
    labeled = sum(1 for r in rows if r.get("text"))
    for r in rows:
        if r.get("text"):
            continue
        file = r["file"]
        bv = file.rsplit("_", 1)[0]
        srt = raw / f"{bv}.ai-zh.srt"
        if not srt.is_file():
            continue
        se = times.get(file)
        if not se or se[0] is None:
            continue
        s, e = float(se[0]), float(se[1])
        lines = parse_srt(srt)
        sel = [(a, b, han) for a, b, han in lines if a >= s - 0.25 and b <= e + 0.25]
        if not sel:
            continue
        cov = sum(max(0.0, min(b, e) - max(a, s)) for a, b, _ in sel)
        if cov / max(e - s, 0.1) < 0.55:
            continue
        text = "".join(han for _, _, han in sel)
        if len(text) < 2:
            continue
        r["text"] = text
        labeled += 1
    idx_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"labeled {labeled}/{len(rows)} in {idx_path}", flush=True)


if __name__ == "__main__":
    main()
