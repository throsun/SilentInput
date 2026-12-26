"""教师模型升级：在冻结的 CNVSR 上加 LoRA（仅 encoder 内 linear/FFN）+ 训练前端/embed/CTC。

- 训练/验证均走与推理一致的三取景平均（crops）前向；
- 训练完成后把 LoRA 增量合并回基座权重，按 finetune 的 adapt safetensors 格式保存，
  可直接被 `evaluate.py --adapt --adapt-path ...` 加载；
- 使用 cache_mouths.py 的缓存口型（若存在）。
用法：python test/lora_finetune.py --epochs 3 --rank 8 --lr 1e-4 --tag lora-v1
"""
import argparse, json, math, re, time
from math import sqrt
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

import engine_path  # noqa
from engine_path import DATA
from cache_mouths import CACHE, load_index
import finetune  # noqa: F401  (reuse load_visual)
from cnvsr import LAYERS, WIDTH, prepare_frames
from spatial_prefix import crops

ADAPT_DIR = DATA / "adapt"
LORA_PAT = re.compile(
    r"^encoder\.encoders\.\d+\.(self_attn\.linear_(q|k|v|out)|feed_forward(_macaron)?\.w_(1|2))\.weight$"
)


class LoRA:
    def __init__(self, weight: torch.Tensor, rank=8, alpha=16, device="cpu"):
        out_f, in_f = weight.shape
        self.A = nn.Parameter(torch.empty(rank, in_f, device=device))
        self.B = nn.Parameter(torch.zeros(out_f, rank, device=device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / rank
        self.enabled = True

    def delta(self):
        return (self.B @ self.A) * self.scale


def edit_distance(a, b):
    n, m = len(a), len(b)
    if not n:
        return m
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
        prev = cur
    return prev[m]


def cer_stats(refs, hyps):
    errs = sum(edit_distance(r, h) for r, h in zip(refs, hyps))
    chars = sum(len(r) for r in refs)
    return {"n": len(refs), "chars": chars, "errors": errs,
            "cer_percent": round(errs * 100 / max(chars, 1), 2),
            "exact": sum(r == h for r, h in zip(refs, hyps))}


@torch.inference_mode()
def greedy_logits(model, mouth):
    streams = []
    for view in crops(mouth):
        cells = model.visual_cells(view)
        x = model._linear("encoder.embed.0", cells.mean(-1)) * sqrt(WIDTH)
        streams.append(model.finish(x, 0))
    features = torch.stack(streams).mean(0)
    return model._linear("ctc.ctc_lo", features).log_softmax(-1).float().cpu().numpy()


def decode(logp, tokens):
    ids = logp.argmax(-1)
    out, prev = [], -1
    for i in ids.tolist():
        if i != prev:
            if i not in (0, 1):
                out.append(tokens[i])
            prev = i
    return "".join(out)


@torch.inference_mode()
def evaluate(model, rows, tokens, device, limit=0):
    hyps, refs = [], []
    for r in (rows[:limit] if limit else rows):
        mouth = np.load(r["npy"])
        hyps.append(decode(greedy_logits(model, mouth), tokens))
        refs.append(r["text"])
    return cer_stats(refs, hyps), hyps


def forward_logp(model, mouth):
    """Three-view averaged CTC log-probs with gradients (same contract as reader.visual)."""
    streams = []
    for view in crops(mouth):
        x = model._visual_map(prepare_frames(view).to(model.device))
        x = x.flatten(2).mean(-1)
        x = model._linear("encoder.embed.0", x) * sqrt(WIDTH)
        streams.append(model.finish(x, 0))
    features = torch.stack(streams).mean(0)
    return model._linear("ctc.ctc_lo", features).log_softmax(-1)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", default="lora-v1")
    cli.add_argument("--train-folder", default="video_train")
    cli.add_argument("--eval-folder", default="video_eval")
    cli.add_argument("--rank", type=int, default=8)
    cli.add_argument("--alpha", type=float, default=16.0)
    cli.add_argument("--epochs", type=int, default=3)
    cli.add_argument("--lr", type=float, default=1e-4)
    cli.add_argument("--lora-lr", type=float, default=None)
    cli.add_argument("--weight-decay", type=float, default=1e-4)
    cli.add_argument("--clip", type=float, default=1.0)
    cli.add_argument("--limit", type=int, default=0)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--eval-every", type=int, default=1)
    cli.add_argument("--from-adapt", type=Path, default=None)
    args = cli.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    tokens = finetune.load_visual("cpu")  # cheap: only for tokens; heavy model built below
    model = finetune.load_visual(str(device), str(args.from_adapt) if args.from_adapt else None)
    print(f"device={device} torch threads ok", flush=True)

    train_rows = [r for r in load_index(args.train_folder) if r.get("text")]
    # filter label chars in vocab
    lookup = {c for i, c in enumerate(model.tokens) if 2 <= i < len(model.tokens) - 1}
    train_rows = [r for r in train_rows if all(c in lookup for c in r["text"])]
    eval_rows = [r for r in load_index(args.eval_folder) if r.get("text") and all(c in lookup for c in r["text"])]
    mf = DATA / args.eval_folder / "score.json"
    if mf.is_file():
        keep = {t["file"] for t in json.loads(mf.read_text(encoding="utf-8"))["takes"]}
        eval_rows = [r for r in eval_rows if r["file"] in keep]
    if args.limit:
        train_rows = train_rows[: args.limit]
    print(f"train={len(train_rows)} eval={len(eval_rows)}", flush=True)

    # trainable base tensors: frontend + embed + ctc head
    base_names = [n for n in model.w if n.startswith(finetune.FRONTEND) and model.w[n].is_floating_point() and "running_" not in n]
    for n in base_names:
        model.w[n].requires_grad_(True)
    params = [{"params": [model.w[n] for n in base_names], "lr": args.lr}]

    # LoRA on encoder linear/FFN
    loras = {}
    lora_params = []
    for name in list(model.w):
        if LORA_PAT.match(name):
            key = name[:-len(".weight")]
            lora = LoRA(model.w[name], args.rank, args.alpha, device).to(device)
            loras[key] = lora
            lora_params += [lora.A, lora.B]
    params.append({"params": lora_params, "lr": args.lora_lr if args.lora_lr is not None else args.lr})
    print(f"base trainable={len(base_names)} tensors, LoRA layers={len(loras)} ({len(lora_params)} tensors)", flush=True)

    orig_linear = model._linear

    def lora_linear(key, x):
        y = orig_linear(key, x)
        lora = loras.get(key)
        if lora is not None and lora.enabled:
            y = y + F.linear(F.linear(x, lora.A), lora.B) * lora.scale
        return y

    model._linear = lora_linear
    opt = torch.optim.AdamW(params, weight_decay=args.weight_decay)

    refs = [r["text"] for r in eval_rows]
    t0 = time.time()
    base_stats, _ = evaluate(model, eval_rows, model.tokens, device)
    print(f"base eval ({time.time()-t0:.0f}s):", json.dumps(base_stats, ensure_ascii=False), flush=True)

    ADAPT_DIR.mkdir(parents=True, exist_ok=True)
    log = {"tag": args.tag, "args": vars(args), "history": [], "base_eval": base_stats, "lora_layers": len(loras)}
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        for n in base_names:
            model.w[n].requires_grad_(True)
        for l in loras.values():
            l.enabled = True
        model.eval()  # keep BN running stats fixed (domain adaptation without extra stats drift)
        order = rng.permutation(len(train_rows))
        agg = {"loss": 0.0, "n": 0, "skip": 0}
        t0 = time.time()
        for k, idx in enumerate(order, 1):
            row = train_rows[idx]
            mouth = np.load(row["npy"])
            target = torch.tensor([model.tokens.index(c) for c in row["text"]], dtype=torch.long)
            if len(target) == 0 or len(target) > len(mouth):
                agg["skip"] += 1
                continue
            opt.zero_grad(set_to_none=True)
            logp = forward_logp(model, mouth)
            loss = F.ctc_loss(logp, target, torch.tensor(len(logp)), torch.tensor(len(target)), blank=0, zero_infinity=True)
            if not torch.isfinite(loss):
                agg["skip"] += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + [model.w[n] for n in base_names], args.clip)
            opt.step()
            agg["loss"] += float(loss); agg["n"] += 1
            if k % 50 == 0:
                print(f"  epoch {epoch} step {k}/{len(order)} loss={agg['loss']/agg['n']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        msg = {"epoch": epoch, "train_loss": round(agg["loss"] / max(agg["n"], 1), 4), "steps": agg["n"], "skip": agg["skip"]}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            st, hyps = evaluate(model, eval_rows, model.tokens, device)
            msg["eval"] = st
            print(f"epoch {epoch} eval:", json.dumps(st, ensure_ascii=False), flush=True)
        log["history"].append(msg)
        print(json.dumps(msg, ensure_ascii=False), flush=True)

        # checkpoint lora params
        ckpt = ADAPT_DIR / f"teacher-{args.tag}-e{epoch}.pt"
        torch.save({
            "lora": {k: {"A": l.A.detach().cpu(), "B": l.B.detach().cpu(), "scale": l.scale} for k, l in loras.items()},
            "base": {n: model.w[n].detach().cpu() for n in base_names},
        }, ckpt)

    # merge LoRA into weights and save as adapt safetensors
    model._linear = orig_linear
    merged = {}
    for n in base_names:
        merged[n] = model.w[n].detach().cpu().contiguous()
    for key, l in loras.items():
        with torch.no_grad():
            model.w[key + ".weight"] = (model.w[key + ".weight"] + l.delta().to(model.device)).contiguous()
            merged[key + ".weight"] = model.w[key + ".weight"].detach().cpu().contiguous()
    out = ADAPT_DIR / f"teacher-{args.tag}.safetensors"
    save_file(merged, str(out))
    st, hyps = evaluate(model, eval_rows, model.tokens, device)
    log["final_eval"] = st
    log["output"] = str(out)
    log["examples"] = [{"ref": r["text"], "hyp": h} for r, h in list(zip([e["text"] for e in eval_rows], hyps))[:12]]
    (ADAPT_DIR / f"report-{args.tag}.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"merged adapt -> {out} final eval:", json.dumps(st, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
