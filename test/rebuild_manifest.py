"""Deterministically rebuild score.json from every present clip + part manifest text."""
import json, shutil
from pathlib import Path

from engine_path import DATA

D = DATA
TARGET = D / "video_train100"
PARTS = D / "parts_aligned"


def main():
    takes_by_file = {}
    mp = TARGET / "score.json"
    if mp.is_file():
        for t in json.loads(mp.read_text(encoding="utf-8")).get("takes", []):
            takes_by_file[t["file"]] = {"file": t["file"], "text": t.get("text", "")}
    for m in PARTS.glob("*/manifest.json"):
        man = json.loads(m.read_text(encoding="utf-8"))
        for t in man.get("takes", []):
            takes_by_file[t["file"]] = {"file": t["file"], "text": t.get("text", "")}
            src = m.parent / t["file"]
            dst = TARGET / t["file"]
            if src.is_file() and not dst.is_file():
                shutil.move(str(src), str(dst))
    present = {p.name for p in TARGET.glob("*.mp4")}
    takes = [takes_by_file.get(name, {"file": name, "text": ""}) for name in sorted(present)]
    # keep only names with a known text if possible; unlabeled fallback allowed but counted
    mp.write_text(json.dumps({"purpose": "evaluation-only", "takes": takes}, ensure_ascii=False, indent=2), encoding="utf-8")
    bvids = {t["file"].rsplit("_", 1)[0] for t in takes}
    labeled = sum(1 for t in takes if t["text"])
    print(f"rebuilt {mp}: takes={len(takes)} speakers={len(bvids)} labeled={labeled}")


if __name__ == "__main__":
    main()
