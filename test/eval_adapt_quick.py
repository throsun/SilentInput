"""Quick greedy-CER evaluation of an adapted CNVSR teacher (single forward per clip).

Usage: python test/eval_adapt_quick.py --adapt adapt/xxx.safetensors \
          --folders video_eval:199,video_eval_male:29,video_train_clause_expand:60
(folder:limit pairs; limit 0 = all)
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

import engine_path  # noqa
from engine_path import DATA
import finetune


def edit_distance(a, b):
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
        prev = cur
    return prev[m]


def greedy(logp, tokens):
    ids = logp.argmax(-1)
    out, prev = [], -1
    for i in ids.tolist():
        if i != prev:
            if i not in (0, 1):
                out.append(tokens[i])
            prev = i
    return "".join(out)


@torch.inference_mode()
def eval_folder(model, folder, limit=0, device="cuda"):
    idx = json.loads((DATA / "cache" / folder / "index.json").read_text(encoding="utf-8"))
    # keep rows that have score.json take (if present) and non-empty text
    sp = DATA / folder / "score.json"
    if sp.is_file():
        keep = {t["file"] for t in json.loads(sp.read_text(encoding="utf-8"))["takes"]}
        idx = [r for r in idx if r["file"] in keep]
    idx = [r for r in idx if (r.get("text") or "").strip()]
    if limit:
        idx = idx[:limit]
    errs = chars = ex = 0
    t0 = time.time(); hyps = []
    for r in idx:
        mouth = np.load(r["npy"])
        logp = finetune.forward_logp(model, mouth).float().cpu().numpy()
        hyp = greedy(logp, model.tokens)
        ref = r["text"]
        errs += edit_distance(ref, hyp); chars += len(ref); ex += int(ref == hyp)
        hyps.append({"ref": ref, "hyp": hyp})
    return {"folder": folder, "n": len(idx), "chars": chars, "errors": errs,
            "cer_percent": round(errs * 100 / max(chars, 1), 2),
            "acc_percent": round(100 - errs * 100 / max(chars, 1), 2),
            "exact": ex, "seconds": round(time.time() - t0, 1), "examples": hyps[:2]}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--adapt", type=Path, default=None)
    cli.add_argument("--folders", default="video_eval_male:29")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--out", type=Path, default=None)
    args = cli.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    model = finetune.load_visual(device, str(args.adapt) if args.adapt else None)
    out = []
    for item in args.folders.split(","):
        f, lim = (item.split(":") + ["0"])[:2]
        res = eval_folder(model, f.strip(), int(lim), device)
        print(json.dumps(res, ensure_ascii=False), flush=True)
        out.append(res)
    if args.out:
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
