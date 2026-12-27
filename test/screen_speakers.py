"""逐 UP 主筛「男声静态单人口播」：取候选视频 → 下 ai-zh 字幕 + 720p → 抽帧测人脸/切镜 → 存正脸照。

流程：每次处理 --batch 个未筛 UP 主（可多进程）；通过者写 state=probe_ok，并由 --sheets 生成正脸联络表，
由人工（多模态查看）标注性别后写回 state.mid.gender。
用法：python test/screen_speakers.py --batch 36 --workers 4
"""
import argparse, json, multiprocessing as mp, re, subprocess, time
from pathlib import Path

import cv2
import numpy as np

import engine_path  # noqa
from engine_path import DATA, REPO
from vision import CHECKPOINTS

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
YT = REPO / ".venv-win" / "Scripts" / "yt-dlp.exe"
COOKIES = DATA / "bili_cookies.txt"
RAW = DATA / "raw"
DISCOVER = DATA / "discover"
FACE_DIR = DISCOVER / "faces"
STATE_PATH = DISCOVER / "screen_state.json"
SHEET_DIR = DISCOVER / "sheets"

# 自媒体/拍摄/剪辑/运营类（几乎全是 B-roll + 切镜，实测 0 通过）直接跳过
META_BAD = re.compile(r"口罩|面罩|蒙面|面具|头套|口部遮挡|剪辑|拍摄|灯光|场景|布景|设备|麦克风|相机|镜头感|口播质|口播拍摄|口播背景|口播灯|口播场|博主|自媒体|流量|涨粉|起号|变现|运营|脚本|A-roll|上镜|出镜|怎么拍|如何拍|录制|调色|封面|完播|选题|素人|相机|手机拍|支架|美颜")
TOPIC_HI = re.compile(r"面试|教资|教师|考研|考公|公务员|法律|律师|心理|职场|沟通|表达|口才|演讲|科普|医生|健康|历史|读书|财经|商业|教育|学习|成长|管理|销售|汇报|普通话|主持|情绪|认知|能力|思维|方法|新闻|主播|播报|评论|时评|访谈|对话|记者|联播|观察|观点|解读")
# 初版只做中文口播：过滤英语教学/外教/中英混杂类内容（口播以英文为主，字幕/口型分布不同）
EN_BAD = re.compile(r"英语|英文|雅思|托福|口语|外教|留学|双语|English|english|四六级|考研英语|单词|音标|听力|语法|商务英语|日常英语|英语角|美式发音|英式发音|AI 英文|Code|代码|编程|Python|Java|Linux|前端|后端", re.I)
FOREIGN_BAD = re.compile(r"老外|歪果仁|外国人|美国人|英国人|德国人|法国人|俄罗斯|日本|韩国|印度|翻译|搬运|外网|海外|查理|芒格|虚拟主播|数字人|二次元|虚拟形象|皮套|Vtuber|VTuber|动漫|动画|AI主播|AI 主播|捏脸|3D 人|卡通")


def load_state():
    if STATE_PATH.is_file():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {}


def save_state(st):
    STATE_PATH.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def get_subtitle(bvid):
    srt = RAW / f"{bvid}.ai-zh.srt"
    if srt.is_file():
        return srt
    for langs, out_langs in (("ai-zh", ["ai-zh"]), ("zh-Hans,zh-CN,zh", ["zh-Hans", "zh-CN", "zh"])):
        subprocess.run([str(YT), "--cookies", str(COOKIES), "https://www.bilibili.com/video/" + bvid,
                        "--write-subs", "--sub-langs", langs, "--skip-download", "-o", str(RAW / bvid)],
                       check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        if srt.is_file():
            return srt
        for lg in out_langs:
            if lg != "ai-zh":
                alt = RAW / f"{bvid}.{lg}.srt"
                if alt.is_file():
                    alt.replace(srt)
                    return srt
    return None
def get_video(bvid):
    video = RAW / f"{bvid}.mp4"
    if video.is_file() and video.stat().st_size >= 10000:
        return video
    for attempt in range(2):
        subprocess.run([str(YT), "--cookies", str(COOKIES), f"https://www.bilibili.com/video/{bvid}",
                        "-f", "30064/30032/bestvideo[ext=mp4]", "-o", str(video), "--no-part",
                        "--retries", "4", "--fragment-retries", "4", "--socket-timeout", "30"],
                       check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
        if video.is_file() and video.stat().st_size >= 10000:
            return video
        time.sleep(3 + attempt * 4)
    return None


def probe_video(video, interval=2.0, max_samples=90):
    det = cv2.FaceDetectorYN.create(str(CHECKPOINTS / "yunet.onnx"), "", (320, 320), 0.80, 0.3)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    nfr = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    dur = nfr / fps if fps else 0.0
    if dur <= 1.0:
        dur = 1.0
    times = np.arange(0.4, dur, interval)
    if len(times) > max_samples:
        idx = np.linspace(0, len(times) - 1, max_samples).astype(int)
        times = times[idx]
    import mouth_quality
    n = single = multi = cuts = occluded = 0
    hrs = []
    prev_hist = None
    best_face = None
    best_area = 0.0
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        n += 1
        h, w = frame.shape[:2]
        scale = min(480.0 / max(h, w), 1.0)
        small = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = det.detect(small)
        nf = 0 if faces is None else len(faces)
        hist = cv2.calcHist([frame], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        cv2.normalize(hist, hist)
        if prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.5:
            cuts += 1
        prev_hist = hist
        if nf == 1:
            single += 1
            mm = mouth_quality.mouth_vis_metrics(frame, (faces[0][4:14] / scale).reshape(5, 2))
            if mm is not None and not mm["visible"]:
                occluded += 1
            x, y, bw, bh = [float(v) / scale for v in faces[0][:4]]
            hrs.append(bh / max(1.0, float(h)))
            area = bw * bh
            if area > best_area and bw > 20 and bh > 20:
                mx, my = bw * 0.22, bh * 0.22
                x0, y0 = max(0, int(x - mx)), max(0, int(y - my))
                x1, y1 = min(w, int(x + bw + mx)), min(h, int(y + bh + my))
                if x1 - x0 > 24 and y1 - y0 > 24:
                    crop = frame[y0:y1, x0:x1]
                    s = 200.0 / max(crop.shape[:2])
                    if s > 1:
                        crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
                    best_face = crop
                    best_area = area
        elif nf > 1:
            multi += 1
    cap.release()
    face_frac = single / n if n else 0.0
    multi_frac = multi / n if n else 0.0
    cuts_pm = cuts / (dur / 60.0) if dur > 0 else 99.0
    vis_frac = 1.0 - occluded / single if single else 0.0
    face_hr = float(np.median(hrs)) if hrs else 0.0
    return {"dur": round(dur, 1), "samples": n, "face_frac": round(face_frac, 3), "multi_frac": round(multi_frac, 3),
            "cuts_per_min": round(cuts_pm, 2), "vis_frac": round(vis_frac, 3), "face_hr": round(face_hr, 3),
            "face": best_face}


def worker(task):
    idx, sp = task
    mid = sp["mid"]
    author = sp.get("author", "")
    tries = []
    for v in sp.get("videos", []):
        bvid = v["bvid"]
        rec = {"mid": mid, "author": author, "bvid": bvid, "title": v.get("title", ""), "duration": v.get("duration", 0)}
        try:
            # 硬性要求：必须有字幕；无可用字幕的视频直接过滤（不再下载视频）
            sub = get_subtitle(bvid)
            rec["has_sub"] = bool(sub)
            if sub is None:
                rec["fail"] = "no_sub"; tries.append(rec.copy()); continue
            video = get_video(bvid)
            if video is None:
                rec["fail"] = "download"; tries.append(rec.copy()); continue
            info = probe_video(video)
            rec.update({k: info[k] for k in ("dur", "face_frac", "multi_frac", "cuts_per_min", "vis_frac", "face_hr")})
            if not (info["face_frac"] >= 0.85 and info["cuts_per_min"] <= 2.5 and info["multi_frac"] <= 0.10
                    and info.get("vis_frac", 0.0) >= 0.80 and info.get("face_hr", 0.0) >= 0.16 and 45 <= info["dur"] <= 750):
                rec["fail"] = "profile"; tries.append(rec.copy()); continue
            face_path = FACE_DIR / f"{mid}.jpg"
            if info["face"] is not None:
                cv2.imwrite(str(face_path), info["face"], [cv2.IMWRITE_JPEG_QUALITY, 88])
                rec["face"] = str(face_path)
            rec["status"] = "probe_ok"
            rec["tries"] = tries
            return idx, rec
        except Exception as exc:  # noqa: BLE001
            rec["fail"] = f"error:{type(exc).__name__}"; tries.append(rec.copy()); continue
    rec = dict(tries[-1]) if tries else {"mid": mid, "author": author, "status": "no_video"}
    rec["status"] = "rejected"
    rec["tries"] = tries
    return idx, rec


def make_sheets(items, cols=5, cell=230):
    """items: [(mid, author, face_path)] -> 生成若干联络表 jpg，返回路径列表。"""
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    rows = 4
    per = cols * rows
    outs = []
    stamp = time.strftime("%H%M%S")
    for s in range(0, len(items), per):
        chunk = items[s:s + per]
        canvas = np.full((rows * cell, cols * cell, 3), 245, np.uint8)
        for k, (mid, author, path) in enumerate(chunk):
            r, c = divmod(k, cols)
            if path and Path(path).is_file():
                im = cv2.imread(str(path))
                if im is not None:
                    sc = min(185 / im.shape[0], cell - 40) / 1.0
                    hh = int(im.shape[0] * min(185 / im.shape[0], (cell - 40) / im.shape[1]))
                    ww = int(im.shape[1] * min(185 / im.shape[0], (cell - 40) / im.shape[1]))
                    imr = cv2.resize(im, (ww, hh))
                    y0 = r * cell + 6 + (185 - hh) // 2
                    x0 = c * cell + (cell - ww) // 2
                    canvas[y0:y0 + hh, x0:x0 + ww] = imr
            cv2.putText(canvas, f"#{s + k + 1}", (c * cell + 6, r * cell + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 60, 160), 2)
            cv2.putText(canvas, str(mid)[:13], (c * cell + 62, r * cell + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
        p = SHEET_DIR / f"sheet_{stamp}_{s // per + 1}.jpg"
        cv2.imwrite(str(p), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
        outs.append({"path": str(p), "items": [{"n": s + i + 1, "mid": it[0], "author": it[1]} for i, it in enumerate(chunk)]})
    return outs


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--batch", type=int, default=36)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--sheets", action="store_true", help="为本批 probe_ok 生成正脸联络表")
    cli.add_argument("--retry-rejected", action="store_true")
    args = cli.parse_args()
    FACE_DIR.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    cand = json.loads((DISCOVER / "speaker_candidates.json").read_text(encoding="utf-8"))["speakers"]
    st = load_state()
    gm_path = DISCOVER / "gender_manual.json"
    if gm_path.is_file():
        for m, g in json.loads(gm_path.read_text(encoding="utf-8")).items():
            if str(m) in st:
                st[str(m)]["gender"] = g
    todo = []
    skipped_meta = 0
    for sp in cand:
        mid = str(sp["mid"])
        cur = st.get(mid)
        if cur is not None and not (args.retry_rejected and cur.get("status") == "rejected"):
            continue
        if any(META_BAD.search(v.get("title", "")) for v in sp.get("videos", [])):
            skipped_meta += 1
            continue
        if any(EN_BAD.search(v.get("title", "")) or EN_BAD.search(sp.get("author", "")) for v in sp.get("videos", [])):
            skipped_meta += 1
            continue
        if any(FOREIGN_BAD.search(v.get("title", "")) or FOREIGN_BAD.search(sp.get("author", "")) for v in sp.get("videos", [])):
            skipped_meta += 1
            continue
        tier = 0 if any(TOPIC_HI.search(v.get("title", "")) for v in sp.get("videos", [])) else 1
        dur_score = min(abs(v.get("duration", 150) - 150) for v in sp.get("videos", []))
        todo.append(((tier, -sp.get("best_score", 0), dur_score), sp))
    todo.sort(key=lambda x: x[0])
    todo = [sp for _, sp in todo[: args.batch]]
    print(f"pending_pool={len(todo)} skipped_meta={skipped_meta}", flush=True)
    if not todo:
        print("no pending speakers", flush=True)
    else:
        print(f"processing {len(todo)} speakers (workers={args.workers})", flush=True)
        tasks = [(i, sp) for i, sp in enumerate(todo)]
        if args.workers <= 1:
            results = [worker(t) for t in tasks]
            for r in results:
                print(f"  {r[0]} {r[1].get('status')} {r[1].get('mid')} {r[1].get('author')} {r[1].get('fail', '')}", flush=True)
        else:
            results = []
            with mp.Pool(args.workers) as pool:
                for res in pool.imap_unordered(worker, tasks):
                    results.append(res)
                    print(f"  {res[1].get('status')} {res[1].get('mid')} {res[1].get('author')} "
                          f"fail={res[1].get('fail', '')} face={res[1].get('face_frac', '-')} cuts={res[1].get('cuts_per_min', '-')}", flush=True)
        for _, rec in results:
            st[str(rec["mid"])] = rec
        save_state(st)
        ok = [r for _, r in results if r.get("status") == "probe_ok"]
        print(f"batch done: probe_ok={len(ok)}/{len(todo)}", flush=True)
    # 统计
    ok_all = [v for v in st.values() if v.get("status") == "probe_ok"]
    male = [v for v in ok_all if v.get("gender") == "male"]
    female = [v for v in ok_all if v.get("gender") == "female"]
    unknown = [v for v in ok_all if not v.get("gender")]
    print(f"STATE probe_ok={len(ok_all)} male={len(male)} female={len(female)} unknown_gender={len(unknown)}", flush=True)
    if args.sheets and unknown:
        unk = sorted(unknown, key=lambda v: str(v["mid"]))
        items = [(v["mid"], v.get("author", ""), v.get("face")) for v in unk]
        sheets = make_sheets(items)
        print(json.dumps(sheets, ensure_ascii=False), flush=True)
        for s in sheets:
            print(f"SHEET {s['path']} items={len(s['items'])}", flush=True)


if __name__ == "__main__":
    main()
