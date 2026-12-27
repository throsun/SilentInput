import argparse, json, re, sys
from pathlib import Path
from time import perf_counter
import numpy as np
import engine_path  # noqa
from engine_path import DATA, REPO
sys.path.insert(0, str(REPO / "research"))
import compare, finetune, optimize, preprocess, reader, vision
from prior import NGramPrior
PRIOR_PATH = DATA / "prior" / "zh.ngram.json.gz"


def load_panel(folder):
    spec = json.loads((folder / "score.json").read_text(encoding="utf-8"))
    for i, row in enumerate(spec["takes"], 1):
        text, name = row.get("text", ""), row.get("file", "")
        if not re.fullmatch(r"[一-鿿]{1,64}", text): raise ValueError(f"Take #{i}: need 1-64 Han")
        path = folder / name
        if not path.is_file(): raise ValueError(f"Take #{i}: missing {name}")
        yield path, text


def recognize(model, lm, prior, mouth, config, strength, weight):
    start = perf_counter()
    if config == "visual": out = reader.read(model, mouth, None)
    elif config == "qwen3": out = reader.read(model, mouth, lm)
    elif config == "pinyin": out = optimize.read(model, mouth, None, pinyin_strength=strength)
    elif config == "prior": out = optimize.read(model, mouth, None, prior=prior, prior_weight=weight)
    elif config == "prior_pinyin": out = optimize.read(model, mouth, None, prior=prior, prior_weight=weight, pinyin_strength=strength)
    elif config == "prior_homophone": out = optimize.read(model, mouth, None, prior=prior, prior_weight=weight, homophone=True)
    elif config == "prior_viseme": out = optimize.read(model, mouth, None, prior=prior, prior_weight=weight, viseme=True)
    elif config == "prior_nasal": out = optimize.read(model, mouth, None, prior=prior, prior_weight=weight, nasal=True)
    elif config == "prior_full": out = optimize.read(model, mouth, None, prior=prior, prior_weight=weight, pinyin_strength=strength, homophone=True, viseme=True, nasal=True)
    else: raise ValueError(config)
    return (*out, (perf_counter() - start) * 1000)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path, default=DATA / "video_eval")
    cli.add_argument("--configs", default="visual,qwen3,prior,prior_full")
    cli.add_argument("--pinyin-strength", type=float, default=0.5)
    cli.add_argument("--prior-weight", type=float, default=0.5)
    cli.add_argument("--prior", type=Path, default=PRIOR_PATH)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--gamma", type=float, default=2.0)
    cli.add_argument("--adapt", action="store_true")
    cli.add_argument("--adapt-path", type=Path, default=None)
    cli.add_argument("--use-cache", action="store_true")
    cli.add_argument("--limit", type=int, default=0)
    args = cli.parse_args()
    panel = list(load_panel(args.folder))
    if args.limit: panel = panel[: args.limit]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    model, lm = finetune.load_adapted(args.device, args.adapt_path or finetune.ADAPT) if args.adapt else reader.load(args.device)
    prior = NGramPrior.load(args.prior) if args.prior.is_file() else None
    cache_index = {}
    if args.use_cache:
        ci = DATA / "cache" / args.folder.name / "index.json"
        if ci.is_file():
            cache_index = {r["file"]: Path(r["npy"]) for r in json.loads(ci.read_text(encoding="utf-8"))}
    print(f"device={model.device} lm={lm is not None} prior={prior is not None} takes={len(panel)} cache={len(cache_index)}", flush=True)
    clips = []
    for path, text in panel:
        npy = cache_index.get(path.name)
        mouth = np.load(npy) if npy is not None and npy.is_file() else preprocess.video_mouth(path, args.gamma)
        clips.append((path.name, text, mouth))
    results = {c: [] for c in configs}; refs = [t for _, t, _ in clips]
    for name, text, mouth in clips:
        for c in configs:
            results[c].append(recognize(model, lm, prior, mouth, c, args.pinyin_strength, args.prior_weight))
    summary = {c: compare.report(refs, results[c]) for c in configs}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
