"""Evaluate student checkpoint with 3 decoders: greedy, CTC prefix beam, beam + n-gram LM rescoring."""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

import engine_path  # noqa
from engine_path import DATA, REPO
sys.path.insert(0, str(REPO / "research"))
import compare
import distill
from cache_mouths import load_index
from cnvsr import load_tokens
from eval_student import build_model
from prior import NGramPrior
from setup_models import CHECKPOINTS


def prefix_beam(logp, beam=8, topk=12):
    out = {}
    row_items = []
    beams = {(): (0.0, -np.inf)}
    for t in range(len(logp)):
        row = logp[t]
        idx = np.argpartition(row, -topk)[-topk:]
        cand = set(int(i) for i in idx if i != 0)
        new = {}
        for pref, (lpb, lpn) in beams.items():
            for c in cand:
                lpc = float(row[c])
                if pref and pref[-1] == c:
                    key = pref
                    o = new.get(key, (-np.inf, -np.inf))
                    n_lp = np.logaddexp(o[1], lpn + lpc)
                    new[key] = (o[0], n_lp)
                else:
                    key = pref + (c,)
                    o = new.get(key, (-np.inf, -np.inf))
                    n_lp = np.logaddexp(o[1], lpn + lpc)
                    n_b = o[0]
                    # from previous blank -> non-blank (order independent)
                    from_b = lpb + lpc
                    merged = np.logaddexp(n_lp, from_b)
                    new[key] = (n_b, merged)
            # blank extension keeps prefix
            o = new.get(pref, (-np.inf, -np.inf))
            lpb_tot = np.logaddexp(o[0], lpb + float(row[0]))
            lpn_tot = np.logaddexp(o[1], lpn + float(row[0]))
            new[pref] = (lpb_tot, lpn_tot)
        ranked = sorted(new.items(), key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]), reverse=True)[:beam]
        beams = dict(ranked)
    best = max(beams.items(), key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]))[0]
    return list(best), [list(k) for k, _ in beams.items()], [float(np.logaddexp(v[0], v[1])) for v in beams.values()]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--ckpt", type=Path, required=True)
    cli.add_argument("--folder", default="video_eval_male")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--out", type=Path, default=None)
    args = cli.parse_args()
    tokens = load_tokens(CHECKPOINTS / "char_units.txt")
    rows = load_index(args.folder)
    mf = DATA / args.folder / "score.json"
    if mf.is_file():
        keep = {t["file"] for t in json.loads(mf.read_text(encoding="utf-8"))["takes"]}
        rows = [r for r in rows if r["file"] in keep]
    model, ck = build_model(args.ckpt, args.device)
    device = next(model.parameters()).device
    refs = [r["text"] for r in rows]
    prior = NGramPrior.load(DATA / "prior" / "zh.ngram.json.gz")
    hyps = {"greedy": [], "beam": [], "beam_lm": []}
    ms = []
    for r in rows:
        x = distill.load_mouth_float(r["npy"])[None].to(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            lp = model(x)[0].cpu().numpy()
        ms.append((time.perf_counter() - t0) * 1000)
        g = distill.decode_greedy(torch.from_numpy(lp))
        b, tops, scores = prefix_beam(lp, beam=8, topk=12)
        texts = ["".join(tokens[k] for k in p) for p in tops]
        hyps["greedy"].append("".join(tokens[k] for k in g))
        hyps["beam"].append("".join(tokens[k] for k in b))
        if texts:
            best_i = max(range(len(texts)), key=lambda i: scores[i] + 0.3 * prior.log_prior(texts[i]))
            hyps["beam_lm"].append(texts[best_i])
        else:
            hyps["beam_lm"].append("")
    out = {"ckpt": str(args.ckpt), "epoch": ck.get("epoch"), "folder": args.folder, "n": len(rows), "decoders": {}}
    for k, h in hyps.items():
        entries = [([t], [t], False, max(m, 0.01)) for t, m in zip(h, ms)]
        r = compare.report(refs, entries)
        out["decoders"][k] = r
        print(k, json.dumps(r, ensure_ascii=False), flush=True)
    out["examples"] = [{"ref": r, "greedy": g, "beam": b} for r, g, b in list(zip(refs, hyps["greedy"], hyps["beam"]))[:5]]
    p = args.out or (Path(args.ckpt).parent / f"beam_eval_{Path(args.ckpt).stem}_{args.folder}.json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ->", p, flush=True)


if __name__ == "__main__":
    main()
