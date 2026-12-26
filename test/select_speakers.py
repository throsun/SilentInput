"""Pick male speakers for train (100) and eval (labeled, up to 10) from screen state."""
import argparse, json
from pathlib import Path

from engine_path import DATA


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--train", type=int, default=100)
    cli.add_argument("--eval", type=int, default=10)
    args = cli.parse_args()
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
    labeled.sort(key=lambda v: str(v["mid"]))
    unlabeled.sort(key=lambda v: str(v["mid"]))
    eval_speakers = labeled[: args.eval]
    eval_mids = {str(v["mid"]) for v in eval_speakers}
    pool = [v for v in labeled[args.eval:] + unlabeled if str(v["mid"]) not in eval_mids]
    train_speakers = pool[: args.train]
    out = {
        "male_total": len(males), "labeled_male": len(labeled),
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
