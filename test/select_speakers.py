"""Pick male speakers for train (100) and eval (labeled, up to 10) from screen state."""
import argparse, json
from pathlib import Path

from engine_path import DATA


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--train", type=int, default=100)
    cli.add_argument("--eval", type=int, default=10)
    cli.add_argument("--allow-unlabeled", action="store_true", help="默认必须有字幕（无字幕说话人不入选）")
    args = cli.parse_args()
    import re
    hi_topic = re.compile(r"新闻|主播|播报|评论|时评|访谈|对话|面对面|主持|开讲|演讲|观点|记者|联播|观察")
    d = DATA / "discover"
    st = json.loads((d / "screen_state.json").read_text(encoding="utf-8"))
    gm = json.loads((d / "gender_manual.json").read_text(encoding="utf-8"))
    for mid, g in gm.items():
        if mid in st:
            st[mid]["gender"] = g
    males = [v for v in st.values() if v.get("status") == "probe_ok" and v.get("gender") == "male"]
    for v in males:
        bv = v.get("bvid")
        v["has_sub"] = bool(bv) and (DATA / "raw" / f"{bv}.ai-zh.srt").is_file()
    labeled = [v for v in males if v.get("has_sub")]
    unlabeled = [v for v in males if not v.get("has_sub")]
    labeled.sort(key=lambda v: (not bool(hi_topic.search(v.get("title") or "")), str(v["mid"])))  # 新闻主播/单人访谈优先
    unlabeled.sort(key=lambda v: str(v["mid"]))
    eval_speakers = labeled[: args.eval]
    eval_mids = {str(v["mid"]) for v in eval_speakers}
    # 必须有字幕：默认不再把无字幕说话人放进训练池
    pool = labeled[args.eval:] + (unlabeled if args.allow_unlabeled else [])
    pool = [v for v in pool if str(v["mid"]) not in eval_mids]
    train_speakers = pool[: args.train]
    out = {
        "male_total": len(males), "labeled_male": len(labeled),
        "dropped_unlabeled_males": 0 if args.allow_unlabeled else len(unlabeled),
        "eval_speakers": [{"mid": v["mid"], "author": v.get("author"), "bvid": v["bvid"]} for v in eval_speakers],
        "train_speakers": [{"mid": v["mid"], "author": v.get("author"), "bvid": v["bvid"]} for v in train_speakers],
        "train_count": len(train_speakers), "eval_count": len(eval_speakers),
    }
    p = d / "speaker_assignment.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"males={len(males)} labeled={len(labeled)} -> train={len(train_speakers)} eval={len(eval_speakers)} -> {p}", flush=True)
    print("eval:", [(v["mid"], v["author"]) for v in eval_speakers], flush=True)


if __name__ == "__main__":
    main()
