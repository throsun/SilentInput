"""用 WBI 签名搜索 API 批量收集候选口播视频与 UP 主（按 mid 去重，供后续筛男声/静态口播）。

输出：discover/search_videos.json（原始结果）与 discover/speaker_candidates.json（按 UP 主聚合，待筛）
用法：python test/discover_search_speakers.py
"""
import argparse, hashlib, json, re, time, urllib.parse, urllib.request
from collections import defaultdict
from pathlib import Path

import engine_path  # noqa
from engine_path import DATA

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
COOKIES = DATA / "bili_cookies.txt"
OUT = DATA / "discover"
MIXIN_TAB = [46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13, 37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4, 22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52]

KEYWORDS = [
    "口播", "口播 干货", "知识 口播", "干货 分享", "职场 干货", "职场 沟通", "面试 技巧", "演讲 技巧",
    "口才 训练", "表达 沟通", "男性 成长", "男生 提升", "法律 科普", "律师 普法", "医生 科普",
    "健康 科普", "心理 科普", "情感 建议", "历史 讲解", "读书 分享", "财经 知识", "商业 思维",
    "创业 经验", "考研 老师", "考公 面试", "教师资格证 面试", "科普 讲解", "科技 评论", "汽车 讲解",
    "管理学 知识", "个人成长 干货", "副业 分享", "销售 技巧", "工作汇报 技巧", "学习方法", "教育 观点",
    "文化 讲解", "军事 科普", "体育 评论", "健身 科普", "哲学 讲解", "文学 分享",
    "公务员 面试", "主持 口才", "普通话 教学", "情商 沟通", "男生 穿搭", "理性 分析", "产品经理 分享",
    # 第 2 轮扩充：知识/法律/心理/职场/教育/健康等男性口播高发领域
    "结构化面试 老师", "无领导 面试", "教师 试讲", "教师 资格证 面试 真题", "法律 解读", "刑法 老师",
    "民法 讲解", "婚姻 律师", "劳动法 讲解", "公司法 讲解", "律师 说 案例", "心理咨询 师", "认知 心理",
    "社会 心理", "职场 建议", "职场 潜规则", "向上管理", "沟通 技巧", "非暴力沟通", "演讲 训练",
    "当众 讲话", "表达 力", "口才 练习", "普通话 测试", "主持人 技巧", "播音 主持", "历史 科普",
    "历史 讲解", "读书 笔记", "财经 解读", "经济学 科普", "商业 观察", "营销 思维", "领导力",
    "创业 故事", "副业 思路", "销售 心理", "面试 官 视角", "HR 面试", "男科 医生", "健身 训练 讲解",
    "减脂 科普", "营养 知识", "睡眠 科普", "程序员 分享", "考研 数学", "考研 英语 老师", "高考 志愿",
    "高中 物理 老师", "时间 管理", "思维 模型", "男性 心理", "情感 咨询", "相亲 建议", "婚姻 经营",
    "家庭教育 爸爸", "人际 交往", "社交 技巧", "口才 培训",
    # 第 3 轮：更多知识/法律/心理/教育/商业/健康类
    "在职 考研", "法硕 老师", "司法考试", "刑辩 律师", "经济学 教授", "金融 分析", "投资 理财 科普",
    "创业 心得", "商业模式 分析", "管理 咨询", "品牌 营销 分享", "广告 文案", "文案 写作",
    "数据分析 入门", "人工智能 科普", "芯片 科普", "通信 科普", "航天 科普", "地理 科普", "物理 科普",
    "数学 科普", "化学 科普", "生物 科普", "医学 科普", "中医 科普", "口腔 医生", "皮肤科 医生",
    "心内科 医生", "体检 科普", "心理学 博士", "心理咨询师 说", "职场 潜规则 揭秘", "面试 官 揭秘",
    "公务员 上岸", "事业单位 面试", "国企 面试", "银行 面试", "教师 招聘 面试", "特岗 教师",
    "高中 班主任", "班主任 经验", "家长 教育", "亲子 沟通", "青春期 教育", "婚姻 情感 律师",
    "相亲 恋爱 建议", "男性 健康", "健身 教练 教", "减脂 饮食", "跑步 科普",
    # 第 4 轮：新闻主播 / 新闻评论 / 单人访谈（用户建议：看新闻蒸馏唇语）
    "新闻主播", "新闻 播报", "主播说联播", "新闻 评论", "时事 评论", "热点 评论", "新闻 解读",
    "央视 主播", "财经 主播", "新闻 观察", "国际 新闻 评论", "军事 评论", "民生 新闻", "新闻 现场",
    "单人 访谈", "人物 访谈", "深度 访谈", "访谈 对话", "创业者 访谈", "主持人 访谈", "面对面 访谈",
    "开讲啦", "一席 演讲", "Ted 演讲 中文", "演讲 现场", "记者 提问", "圆桌 访谈", "对话 节目",
    "故事 分享 现场", "观点 分享", "时评", "评论员", "观察者", "新闻 频道 主播",
]

BAD = re.compile(r"游戏|动画|鬼畜|影视|电影|电视剧|短剧|综艺|音乐|歌曲|唱歌|翻唱|舞蹈|吃播|探店|旅游|vlog|Vlog|VLOG|直播回放|直播录像|开箱|搞笑|搞笑|混剪|片花|预告|reaction")
GOOD = re.compile(r"口播|干货|分享|知识|科普|讲解|老师|律师|医生|职场|面试|沟通|表达|演讲|口才|心理|历史|读书|财经|法律|教育|学习|成长|思维|观点|评论|技巧|方法|经验|指南|建议|分析|解读|原理|为什么|怎么|如何|揭秘|聊|说|谈|讲|主持|普通话|情商|副业|销售|汇报|管理|创业|理性|产品|别再|一定要|原来|其实|今天|避坑|底层|逻辑")


def read_cookie():
    parts = []
    for line in COOKIES.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        c = line.split("\t")
        if len(c) >= 7:
            parts.append(f"{c[5]}={c[6]}")
    return "; ".join(parts)


def get_json(url, cookie, referer="https://search.bilibili.com/"):
    h = {"User-Agent": UA, "Referer": referer, "Accept": "application/json, text/plain, */*"}
    if cookie:
        h["Cookie"] = cookie
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def mixin_key(img, sub):
    return "".join((img + sub)[i] for i in MIXIN_TAB)[:32]


def wbi_sign(params, mkey):
    p = dict(params)
    p["wts"] = int(time.time())
    p = {k: "".join(c for c in str(v) if c not in "!'()*") for k, v in sorted(p.items())}
    q = urllib.parse.urlencode(p)
    p["w_rid"] = hashlib.md5((q + mkey).encode()).hexdigest()
    return urllib.parse.urlencode(dict(sorted(p.items())))


def parse_dur(s):
    if isinstance(s, (int, float)):
        return int(s)
    try:
        parts = [int(x) for x in str(s).split(":")]
    except ValueError:
        return 0
    t = 0
    for x in parts:
        t = t * 60 + x
    return t


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--pages", type=int, default=2)
    cli.add_argument("--page-size", type=int, default=30)
    cli.add_argument("--sleep", type=float, default=1.3)
    cli.add_argument("--min-dur", type=int, default=55)
    cli.add_argument("--max-dur", type=int, default=600)
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ck = read_cookie()
    spi = get_json("https://api.bilibili.com/x/frontend/finger/spi", ck, "https://www.bilibili.com/")
    if spi.get("code") == 0:
        ck = f"{ck}; buvid3={spi['data']['b_3']}; buvid4={spi['data']['b_4']}; b_nut={int(time.time())}"
    nav = get_json("https://api.bilibili.com/x/web-interface/nav", ck)
    if nav.get("code") != 0:
        raise SystemExit(f"nav failed: {nav.get('code')} {nav.get('message')}")
    img = nav["data"]["wbi_img"]["img_url"].rsplit("/", 1)[-1].split(".")[0]
    sub = nav["data"]["wbi_img"]["sub_url"].rsplit("/", 1)[-1].split(".")[0]
    mkey = mixin_key(img, sub)

    raw_path = OUT / "search_videos.json"
    raw = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.is_file() else []
    seen = {v["bvid"] for v in raw}
    for kw in KEYWORDS:
        for page in range(1, args.pages + 1):
            p = {"search_type": "video", "keyword": kw, "page": page, "page_size": args.page_size,
                 "order": "totalrank", "platform": "web", "web_location": "1430650"}
            url = "https://api.bilibili.com/x/web-interface/wbi/search/type?" + wbi_sign(p, mkey)
            try:
                d = get_json(url, ck, "https://search.bilibili.com/all?keyword=" + urllib.parse.quote(kw))
            except Exception as exc:  # noqa: BLE001
                print(f"ERR kw={kw} p{page}: {exc}", flush=True)
                time.sleep(3)
                continue
            if d.get("code") != 0:
                print(f"code={d.get('code')} kw={kw} p{page}: {d.get('message')}", flush=True)
                time.sleep(2)
                continue
            added = 0
            for v in (d.get("data") or {}).get("result") or []:
                bv = v.get("bvid")
                if not bv or bv in seen:
                    continue
                seen.add(bv)
                added += 1
                pic = str(v.get("pic") or "")
                if pic.startswith("//"):
                    pic = "https:" + pic
                raw.append({
                    "bvid": bv,
                    "title": re.sub(r"<[^>]+>", "", v.get("title") or ""),
                    "mid": v.get("mid"),
                    "author": v.get("author"),
                    "duration": parse_dur(v.get("duration", 0)),
                    "play": v.get("play"),
                    "pubdate": v.get("pubdate"),
                    "kw": kw,
                    "pic": pic,
                })
            print(f"[{len(raw)}] kw={kw} p{page} +{added}", flush=True)
            time.sleep(args.sleep)
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

    # 按 UP 主聚合 + 标题/时长初筛
    owners = defaultdict(list)
    for v in raw:
        mid = v.get("mid")
        if not mid:
            continue
        if not (args.min_dur <= v["duration"] <= args.max_dur):
            continue
        if BAD.search(v["title"]):
            continue
        score = 2 if GOOD.search(v["title"]) else 0
        if v["kw"] and v["kw"] in v["title"]:
            score += 1
        v["score"] = score
        owners[mid].append(v)
    cands = []
    for mid, vs in owners.items():
        vs.sort(key=lambda v: (-v["score"], abs(v["duration"] - 150)))
        pick = vs[:2]
        cands.append({
            "mid": mid, "author": pick[0]["author"],
            "best_score": max(v["score"] for v in pick),
            "videos": pick,
        })
    cands.sort(key=lambda c: (-c["best_score"], min(abs(v["duration"] - 150) for v in c["videos"])))
    out = OUT / "speaker_candidates.json"
    out.write_text(json.dumps({"count": len(cands), "speakers": cands}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"raw={len(raw)} candidate_speakers={len(cands)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
