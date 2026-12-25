"""给定 B 站 UP 主 mid，用 WBI 签名拉取全部投稿视频元数据（公开 API，本地读取 cookie）。

输出：<data>/discover/space_<mid>.json
用法：python test/bili_space_list.py 690872544
"""
import argparse, hashlib, json, time, urllib.parse, urllib.request
from pathlib import Path

import engine_path  # noqa
from engine_path import DATA

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
COOKIES = DATA / "bili_cookies.txt"
MIXIN_KEY_ENC_TAB = [46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13, 37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4, 22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52]


def read_cookie_header():
    parts = []
    for line in COOKIES.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) >= 7:
            parts.append(f"{cols[5]}={cols[6]}")
    return "; ".join(parts)


def get_json(url, cookie=None, referer="https://www.bilibili.com/"):
    headers = {"User-Agent": UA, "Referer": referer, "Accept": "application/json, text/plain, */*"}
    if cookie:
        headers["Cookie"] = cookie
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def get_buvid():
    d = get_json("https://api.bilibili.com/x/frontend/finger/spi")
    if d.get("code") == 0:
        return f"buvid3={d['data']['b_3']}; buvid4={d['data']['b_4']}"
    return ""


def mixin_key(img_key, sub_key):
    orig = img_key + sub_key
    return "".join(orig[i] for i in MIXIN_KEY_ENC_TAB)[:32]


def wbi_query(params, mkey):
    p = dict(params); p["wts"] = int(time.time())
    p = {k: "".join(c for c in str(v) if c not in "!'()*") for k, v in sorted(p.items())}
    query = urllib.parse.urlencode(p)
    p["w_rid"] = hashlib.md5((query + mkey).encode()).hexdigest()
    return urllib.parse.urlencode(dict(sorted(p.items())))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mid")
    cli.add_argument("--pages", type=int, default=0, help="0=all")
    args = cli.parse_args()
    cookie = read_cookie_header()
    buvid = get_buvid()
    if buvid:
        cookie = (cookie + "; " + buvid) if cookie else buvid
    nav = get_json("https://api.bilibili.com/x/web-interface/nav", cookie)
    wbi = nav["data"]["wbi_img"]
    img_key = wbi["img_url"].rsplit("/", 1)[-1].split(".")[0]
    sub_key = wbi["sub_url"].rsplit("/", 1)[-1].split(".")[0]
    mkey = mixin_key(img_key, sub_key)
    items, page = [], 1
    total = None
    while True:
        params = {"mid": args.mid, "ps": 50, "pn": page, "keyword": "", "order": "pubdate", "order_avoided": "true",
                  "platform": "web", "web_location": "333.1387", "tid": 0}
        url = "https://api.bilibili.com/x/space/wbi/arc/search?" + wbi_query(params, mkey)
        d = get_json(url, cookie, referer=f"https://space.bilibili.com/{args.mid}/video")
        if d.get("code") != 0:
            print("API error:", d.get("code"), d.get("message"), flush=True)
            break
        data = d["data"]
        total = data["page"]["count"]
        vl = data.get("list", {}).get("vlist", [])
        if not vl:
            break
        for v in vl:
            items.append({
                "bvid": v["bvid"], "title": v["title"].replace('<em class="keyword">', "").replace("</em>", ""),
                "duration": v["length"], "created": v["created"], "play": v.get("play", 0),
                "desc": (v.get("description") or "")[:160], "owner": data.get("list", {}).get("tname", ""),
            })
        print(f"page {page}: +{len(vl)} (total {len(items)}/{total})", flush=True)
        if len(items) >= total or (args.pages and page >= args.pages):
            break
        page += 1
        time.sleep(0.8)
    out = DATA / "discover" / f"space_{args.mid}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"mid": args.mid, "total": total, "items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out} ({len(items)} videos)", flush=True)


if __name__ == "__main__":
    main()
