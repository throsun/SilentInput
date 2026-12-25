"""用 B 站公开 API 从种子视频做 related 图扩展，收集候选口播视频元数据。

不下载任何媒体，不需要登录。输出：<data>/discover/related_graph.json
"""
import argparse, json, re, time
import urllib.request
from collections import deque
from pathlib import Path
from urllib.parse import quote

import engine_path  # noqa
from engine_path import DATA

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
SEEDS = ["BV1q64y1v73N", "BV197UWzZE3j", "BV1qU7U61EeB", "BV1dsh86xEfZ"]
OUT_DIR = DATA / "discover"

GOOD = re.compile(r"口播|说话|演讲|表达|沟通|聊天|面试|职场|口才|主持|社恐|社交|眼神|心理|情绪|思维|认知|科普|演讲|朗读|播讲|念稿|声音|语气|逻辑|干货|训练|技巧|方法|职场|求职|汇报|述职|销售|沟通|情商|读书|法律|考试|考研|学习方法|自我提升|个人成长|观点|评论|分享")
BAD = re.compile(r"游戏|动画|鬼畜|舞蹈|音乐|翻唱|MV|短剧|电视剧|电影|影视|剪辑|混剪|二创|解说|影评|开箱|测评|探店|美食|旅行|vlog|Vlog|VLOG|直播回放|录播|演唱会|相声|小品|新闻|剪辑|教程|AI|Stable|Midjourney|教程|Python|编程|代码|软件|App|手机|电脑|显卡|装机|车评|汽车|宠物|猫|狗|健身|篮球|足球|游戏直播")


def get_json(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": "https://www.bilibili.com/"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def clean(s):
    return re.sub(r"<[^>]+>", "", s or "").strip()


def meta_from_view(v):
    return {
        "bvid": v["bvid"], "title": clean(v.get("title")), "duration": v.get("duration", 0),
        "owner": (v.get("owner") or {}).get("name", ""), "desc": clean((v.get("desc") or "")[:160]),
        "tid": v.get("tid"), "tname": v.get("tname", ""), "views": (v.get("stat") or {}).get("view", 0),
    }


def meta_from_related(v):
    return {
        "bvid": v["bvid"], "title": clean(v.get("title")), "duration": v.get("duration", 0),
        "owner": (v.get("owner") or {}).get("name", ""), "desc": clean((v.get("desc") or "")[:160]),
        "tid": v.get("tid"), "tname": v.get("tname", ""), "views": (v.get("stat") or {}).get("view", 0),
    }


def score(m):
    title = (m["title"] + " " + m["desc"])
    if BAD.search(title):
        return -2
    return 1 if GOOD.search(title) else 0


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--seeds", nargs="+", default=SEEDS)
    cli.add_argument("--depth", type=int, default=2)
    cli.add_argument("--max-expand", type=int, default=90)
    cli.add_argument("--sleep", type=float, default=0.35)
    args = cli.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    graph_path = OUT_DIR / "related_graph.json"
    known = {}
    if graph_path.is_file():
        for m in json.loads(graph_path.read_text(encoding="utf-8")):
            known[m["bvid"]] = m
    queue = deque((b, 0) for b in args.seeds)
    expanded = set()
    count = 0
    while queue and count < args.max_expand:
        bvid, depth = queue.popleft()
        if bvid in expanded or depth > args.depth:
            continue
        expanded.add(bvid)
        count += 1
        try:
            if bvid not in known:
                d = get_json(f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}")
                if d.get("code") == 0:
                    known[bvid] = meta_from_view(d["data"])
            d = get_json(f"https://api.bilibili.com/x/web-interface/archive/related?bvid={bvid}")
            time.sleep(args.sleep)
            if d.get("code") != 0:
                print(f"related fail {bvid}: {d.get('code')} {d.get('message')}", flush=True)
                continue
            added = 0
            for v in d.get("data") or []:
                rid = v.get("bvid")
                if not rid:
                    continue
                if rid not in known:
                    m = meta_from_related(v)
                    m["score"] = score(m)
                    known[rid] = m; added += 1
                if depth + 1 <= args.depth and v.get("duration", 0) <= 1800:
                    m = known[rid]
                    if depth + 1 == 1 or (m.get("score", 0) >= 1 and v.get("duration", 0) >= 60):
                        queue.append((rid, depth + 1))
            print(f"[{count}] d{depth} {bvid} -> {len(d.get('data') or [])} related, +{added} new, queue={len(queue)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"ERR {bvid}: {exc}", flush=True)
        if count % 5 == 0:
            items = sorted(known.values(), key=lambda m: (-m.get("score", 0), -(m.get("views") or 0)))
            graph_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    for m in known.values():
        m["score"] = score(m)
    items = sorted(known.values(), key=lambda m: (-m["score"], -(m.get("views") or 0)))
    graph_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"total {len(items)} videos -> {graph_path}", flush=True)


if __name__ == "__main__":
    main()
