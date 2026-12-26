import json, shutil, subprocess, time
from pathlib import Path

from engine_path import DATA

D = DATA / "discover"
RAW = DATA / "raw"
OUT = DATA / "raw_female_backup"
OUT.mkdir(exist_ok=True)
YT = DATA.parent / "SilentInput" / ".venv-win" / "Scripts" / "yt-dlp.exe"
if not YT.is_file():
    YT = Path(r"C:\git\SilentInput\.venv-win\Scripts\yt-dlp.exe")
COOKIES = DATA / "bili_cookies.txt"

st = json.loads((D / "screen_state.json").read_text(encoding="utf-8"))
gm = json.loads((D / "gender_manual.json").read_text(encoding="utf-8"))
fem = [v for v in st.values() if gm.get(str(v.get("mid"))) == "female" and v.get("status") == "probe_ok" and v.get("bvid")]
print("female probe_ok:", len(fem), flush=True)
for i, v in enumerate(fem, 1):
    bv = v["bvid"]
    dst = OUT / f"{bv}.mp4"
    srt_src = RAW / f"{bv}.ai-zh.srt"
    srt_dst = OUT / f"{bv}.ai-zh.srt"
    if srt_src.is_file() and not srt_dst.is_file():
        shutil.copy2(srt_src, srt_dst)
    if not dst.is_file() or dst.stat().st_size < 10000:
        subprocess.run([str(YT), "--cookies", str(COOKIES), f"https://www.bilibili.com/video/{bv}",
                        "-f", "30064/30032/bestvideo[ext=mp4]", "-o", str(dst), "--no-part",
                        "--retries", "4", "--fragment-retries", "4", "--socket-timeout", "30"],
                       check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
    if not srt_dst.is_file():
        subprocess.run([str(YT), "--cookies", str(COOKIES), f"https://www.bilibili.com/video/{bv}",
                        "--write-subs", "--sub-langs", "ai-zh,zh-Hans,zh-CN,zh", "--skip-download",
                        "-o", str(OUT / bv)],
                       check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    print(f"[{i}/{len(fem)}] {bv} mp4={dst.is_file()} srt={srt_dst.is_file()}", flush=True)
    time.sleep(1.2)
print("done ->", OUT, flush=True)
