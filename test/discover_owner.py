"""用 related 图从种子视频出发，收集指定 UP 主(mid) 的投稿列表。

B 站空间列表 API 对非浏览器指纹返回 412/-352；related 接口公开可用，且同作者视频占比高。
用法：python test/discover_owner.py 690872544 --seeds BV1SoySzpEEq BV1s61XzdEU2 --max-collect 40
输出：<data>/discover/owner_<mid>.json
"""
import argparse, json, time, urllib.request
from collections import deque
from pathlib import Path

import engine_path  # noqa
from engine_path import DATA

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": "https://www.bilibili.com/"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def clean(s):
    return (s or "").replace('<em class="keyword">', "").replace("</em>", "").strip()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mid", type=int)
    cli.add_argument("--seeds", nargs="+", required=True)
    cli.add_argument("--max-collect", type=int, default=40)
    cli.add_argument("--min-dur", type=int, default=45)
    cli.add_argument("--max-dur", type=int, default=900)
    cli.add_argument("--max-expand", type=int, default=80)
    cli.add_argument("--sleep", type=float, default=0.5)
    args = cli.parse_args()
    out_path = DATA / "discover" / f"owner_{args.mid}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    found = {}
    if out_path.is_file():
        for v in json.loads(out_path.read_text(encoding="utf-8"))["items"]:
            found[v["bvid"]] = v
    queue = deque(args.seeds)
    seen_seed = set()
    expansions = 0
    while queue and expansions < args.max_expand and len(found) < args.max_collect:
        bvid = queue.popleft()
        if bvid in seen_seed:
            continue
        seen_seed.add(bvid)
        expansions += 1
        try:
            info = get_json(f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}")
            if info.get("code") != 0:
                continue
            data = info["data"]
            if data["owner"]["mid"] == args.mid:
                found.setdefault(bvid, {
                    "bvid": bvid, "title": clean(data.get("title")), "duration": data.get("duration", 0),
                    "desc": clean((data.get("desc") or "")[:160]), "views": (data.get("stat") or {}).get("view", 0),
                    "owner": data["owner"]["name"],
                })
                if len(found) >= args.max_collect:
                    break
            rd = get_json(f"https://api.bilibili.com/x/web-interface/archive/related?bvid={bvid}")
            time.sleep(args.sleep)
            for x in rd.get("data") or []:
                if x["owner"]["mid"] == args.mid and x["bvid"] not in found and x["bvid"] not in seen_seed:
                    d = x.get("duration", 0)
                    if args.min_dur <= d <= args.max_dur:
                        queue.appendleft(x["bvid"])
                    else:
                        queue.append(x["bvid"])
                    found[x["bvid"]] = {
                        "bvid": x["bvid"], "title": clean(x.get("title")), "duration": d,
                        "desc": clean((x.get("desc") or "")[:160]), "views": (x.get("stat") or {}).get("view", 0),
                        "owner": x["owner"]["name"],
                    }
            print(f"[{expansions}] {bvid} -> total {len(found)}/{args.max_collect}, queue={len(queue)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"ERR {bvid}: {exc}", flush=True)
        if expansions % 5 == 0:
            items = sorted(found.values(), key=lambda v: v["duration"])
            out_path.write_text(json.dumps({"mid": args.mid, "count": len(items), "items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
    items = sorted(found.values(), key=lambda v: v["duration"])
    out_path.write_text(json.dumps({"mid": args.mid, "count": len(items), "items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path} ({len(items)} videos)", flush=True)
    for v in items[:40]:
        print(f"  {v['bvid']} {v['duration']:4d}s {v['views']:>7} {v['title'][:40]}", flush=True)


if __name__ == "__main__":
    main()
