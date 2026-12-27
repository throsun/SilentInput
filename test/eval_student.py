"""Evaluate a distilled student checkpoint: han/pinyin/initial/final error rates, exact, per-speaker CER and latency.

Usage: python test/eval_student.py --ckpt C:/git/silentinput-data/student/student-v2.pt --folder video_eval_male
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

import engine_path  # noqa
from engine_path import DATA, REPO
sys.path.insert(0, str(REPO / "research"))
import compare
import distill
import syllable_lm as slm
from cache_mouths import load_index
from cnvsr import VOCAB_SIZE, load_tokens
from prior import NGramPrior
from setup_models import CHECKPOINTS


def build_model(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    dilations = tuple(int(x) for x in str(cfg.get("dilations", "1,2,4,8,16")).split(","))
    model = distill.LipStudent(cfg.get("width", 1.0), cfg.get("dim", 256), dilations,
                               vocab=cfg.get("vocab_size", VOCAB_SIZE))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck


@torch.inference_mode()
def predict(model, rows, tokens, device="cpu", batch_size=8, table=None, converter=None, lm_beam=16, lm_topk=10):
    model.eval()
    hyps, syl_hyps = {}, {}
    times = {}
    order = sorted(range(len(rows)), key=lambda i: np.load(rows[i]["npy"], mmap_mode="r").shape[0])
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        batch = [rows[i] for i in idx]
        tmax = max(np.load(batch[j]["npy"], mmap_mode="r").shape[0] for j in range(len(batch)))
        xs = torch.zeros(len(batch), tmax, 88, 88)
        t_lens = []
        for j, r in enumerate(batch):
            x = distill.load_mouth_float(r["npy"])
            t_lens.append(len(x))
            xs[j, :len(x)] = x
        t0 = time.perf_counter()
        logp = model(xs.to(device))
        elapsed = (time.perf_counter() - t0) * 1000
        for j, i in enumerate(idx):
            ids = distill.decode_greedy(logp[j, :t_lens[j]].float().cpu())
            if table is not None and converter is not None:
                sy = [table["syllables"][k - 1] for k in ids if 1 <= k <= table["n"]]
                syl_hyps[i] = sy
                hyps[i] = converter.decode(sy, beam=lm_beam, topk=lm_topk)
            else:
                hyps[i] = "".join(tokens[k] for k in ids)
            times[i] = elapsed / len(batch)
    if table is not None and converter is not None:
        return [hyps[i] for i in range(len(rows))], [syl_hyps[i] for i in range(len(rows))], [times[i] for i in range(len(rows))]
    return [hyps[i] for i in range(len(rows))], None, [times[i] for i in range(len(rows))]


def edit_distance(a, b):
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[m]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--ckpt", type=Path, required=True)
    cli.add_argument("--folder", default="video_eval_male")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--limit", type=int, default=0)
    cli.add_argument("--out", type=Path, default=None)
    cli.add_argument("--examples", type=int, default=4)
    args = cli.parse_args()
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    tokens = load_tokens(CHECKPOINTS / "char_units.txt")
    rows = load_index(args.folder)
    if rows is None:
        raise SystemExit(f"run cache_mouths.py for {args.folder} first")
    mf = DATA / args.folder / "score.json"
    if mf.is_file():
        keep = {t["file"] for t in json.loads(mf.read_text(encoding="utf-8"))["takes"]}
        rows = [r for r in rows if r["file"] in keep]
    if args.limit:
        rows = rows[: args.limit]
    model, ck = build_model(args.ckpt, device)
    cfg = ck.get("config") or {}
    table = converter = None
    if cfg.get("arch") == "syllable":
        table = slm.build_table(tokens, DATA / "student" / "syllable_table.json")
        prior = NGramPrior.load(DATA / "prior" / "zh.ngram.json.gz")
        converter = slm.PinyinConverter(prior, tokens, cache_path=DATA / "prior" / "pinyin_candidates.json")
    nparams = sum(p.numel() for p in model.parameters())
    t0 = time.time()
    hyps, syl_hyps, per_ms = predict(model, rows, tokens, device, table=table, converter=converter)
    refs = [r["text"] for r in rows]
    entries = [([h], [h], False, max(ms, 0.01)) for h, ms in zip(hyps, per_ms)]
    report = compare.report(refs, entries)
    report["ckpt"] = str(args.ckpt)
    report["ckpt_epoch"] = ck.get("epoch")
    report["folder"] = args.folder
    report["params"] = nparams
    report["eval_seconds"] = round(time.time() - t0, 1)
    if syl_hyps is not None:
        ref_syl = [[slm.char_syllable(c) or "" for c in r] for r in refs]
        se = sum(edit_distance(a, b) for a, b in zip(ref_syl, syl_hyps))
        sc = sum(len(a) for a in ref_syl)
        report["syllable_cer_percent"] = round(se * 100 / max(sc, 1), 2)
    report["examples"] = [{"ref": r, "hyp": h} for r, h in list(zip(refs, hyps))[: args.examples]]
    groups = {}
    for row, ref, hyp in zip(rows, refs, hyps):
        g = row["file"].rsplit("_", 1)[0]
        groups.setdefault(g, []).append((ref, hyp))
    sp = []
    for g, pairs in sorted(groups.items()):
        e = sum(edit_distance(a, b) for a, b in pairs)
        c = sum(len(a) for a, _ in pairs)
        sp.append({"bvid": g, "n": len(pairs), "chars": c, "cer_percent": round(e * 100 / max(c, 1), 2)})
    report["speakers"] = sp
    if sp:
        cers = [s["cer_percent"] for s in sp]
        report["speaker_summary"] = {
            "count": len(sp),
            "mean_cer": round(float(np.mean(cers)), 2),
            "median_cer": round(float(np.median(cers)), 2),
            "min": min(cers), "max": max(cers),
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
