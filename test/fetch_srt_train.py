import sys
from pathlib import Path

sys.path.insert(0, "C:/git/SilentInput/test")
import engine_path  # noqa
from engine_path import DATA
from screen_speakers import get_subtitle

target = DATA / "video_train100"
bvids = sorted({p.name.rsplit("_", 1)[0] for p in target.glob("*.mp4")})
print("bvids:", len(bvids), flush=True)
got = 0
for i, bv in enumerate(bvids, 1):
    srt = get_subtitle(bv)
    if srt is not None:
        got += 1
    if i % 20 == 0:
        print(f"[{i}/{len(bvids)}] got={got}", flush=True)
print("done subtitles:", got, "/", len(bvids), flush=True)
