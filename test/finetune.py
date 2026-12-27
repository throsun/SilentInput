import argparse, json
from math import sqrt
from pathlib import Path
import engine_path  # noqa
from engine_path import DATA
import numpy as np, torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
import preprocess, reader
from cnvsr import LAYERS, WIDTH, prepare_frames
from spatial_prefix import crops
ADAPT = DATA / "adapt" / "visual-domain-v1.safetensors"
FRONTEND = ("encoder.frontend.", "encoder.embed.", "ctc.")


def forward_logp(model, mouth, views=3):
    """Multi-view averaged CTC log-probs (views=1 center only for faster training)."""
    streams = []
    cs = list(crops(mouth))
    if views == 1:
        cs = cs[:1]
    elif views == 2:
        cs = cs[:2]
    for view in cs:
        x = model._visual_map(prepare_frames(view).to(model.device))
        x = x.flatten(2).mean(-1)
        x = model._linear("encoder.embed.0", x) * sqrt(WIDTH)
        streams.append(model.finish(x, 0))
    features = torch.stack(streams).mean(0)
    return model._linear("ctc.ctc_lo", features).log_softmax(-1)


def load_pairs(folder, model):
    spec = json.loads((folder / "score.json").read_text(encoding="utf-8"))
    lookup = {c: i for i, c in enumerate(model.tokens) if 2 <= i < len(model.tokens) - 1}
    cache_index = DATA / "cache" / folder.name / "index.json"
    cache = {}
    if cache_index.is_file():
        from pathlib import Path as _P
        for r in json.loads(cache_index.read_text(encoding="utf-8")):
            cache[r["file"]] = _P(r["npy"])
    pairs = []
    for take in spec["takes"]:
        label = take.get("text", "")
        if not label or any(c not in lookup for c in label): continue
        npy = cache.get(take["file"])
        # 缓存命中时只存路径，训练时按需 np.load（避免 500+ 段口型常驻内存）
        if npy is not None and npy.is_file():
            source = npy
        elif cache:
            continue  # 有缓存索引但本片段没缓存 = 人脸跟踪失败/损坏片段，直接跳过
        else:
            source = preprocess.video_mouth(folder / take["file"])
        length = int(np.load(npy, mmap_mode="r").shape[0]) if isinstance(source, Path) else len(source)
        target = torch.tensor([lookup[c] for c in label], dtype=torch.long)
        if len(target) > length: continue
        pairs.append((source, target, label))
    return pairs


def _mouth(source):
    return source if isinstance(source, np.ndarray) else np.load(source)


def load_visual(device="cpu", path=None):
    from cnvsr import CNVSR
    from setup_models import CHECKPOINTS, MODEL
    model = CNVSR(CHECKPOINTS / MODEL, CHECKPOINTS / "char_units.txt", device)
    if path and Path(path).is_file():
        for name, tensor in load_file(str(path)).items(): model.w[name] = tensor.to(model.device)
    return model


def load_adapted(device="cpu", path=ADAPT):
    return load_visual(device, path), None


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--train-folder", type=str, default=str(DATA / "video_train"), help="逗号分隔多个缓存目录")
    cli.add_argument("--replay-folder", type=str, default="", help="回放域缓存目录（如旧域 video_train）")
    cli.add_argument("--replay-ratio", type=float, default=0.0)
    cli.add_argument("--epochs", type=int, default=6)
    cli.add_argument("--lr", type=float, default=1e-4)
    cli.add_argument("--encoder", action="store_true")
    cli.add_argument("--device", default="auto")
    cli.add_argument("--out", type=Path, default=ADAPT)
    cli.add_argument("--from-adapt", type=Path, default=None, help="在已有 adapt 基础上继续微调")
    cli.add_argument("--max-new", type=int, default=0, help="新域样本随机抽样上限（0=全部）")
    cli.add_argument("--views", type=int, default=3, help="训练前向取景数：1=仅中心（约3倍速）、3=三取景平均（同推理）")
    args = cli.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model = load_visual(device, str(args.from_adapt) if args.from_adapt else None)
    prefixes = FRONTEND + (("encoder.encoders.",) if args.encoder else ())
    names = [n for n in model.w if n.startswith(prefixes) and model.w[n].is_floating_point() and "running_" not in n]
    params = []
    for n in names: model.w[n].requires_grad_(True); params.append(model.w[n])
    pairs = []
    for _f in [x.strip() for x in args.train_folder.split(",") if x.strip()]:
        pairs += load_pairs(Path(_f) if Path(_f).is_absolute() else DATA / _f, model)
    if args.max_new and len(pairs) > args.max_new:
        sel = np.random.default_rng(0).choice(len(pairs), size=args.max_new, replace=False)
        pairs = [pairs[int(i)] for i in sel]
    print(f"new_train_pairs={len(pairs)}", flush=True)
    if args.replay_folder and args.replay_ratio > 0 and pairs:
        rp = load_pairs(Path(args.replay_folder) if Path(args.replay_folder).is_absolute() else DATA / args.replay_folder, model)
        n_rep = int(round(len(pairs) * args.replay_ratio / max(1e-6, 1 - args.replay_ratio)))
        if rp and n_rep:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(rp), size=n_rep, replace=n_rep > len(rp))
            pairs += [rp[int(i)] for i in idx]
    if not pairs: raise SystemExit("No usable training pairs.")
    print(f"{len(pairs)} clips, {len(params)} trainable tensors, encoder={args.encoder}, device={device}", flush=True)
    optimizer = torch.optim.Adam(params, lr=args.lr)
    import time as _time
    for epoch in range(args.epochs):
        order = np.random.default_rng(epoch).permutation(len(pairs)); total = 0.0
        _t0 = _time.time()
        for _k, i in enumerate(order, 1):
            source, target, _ = pairs[i]
            mouth = _mouth(source)
            optimizer.zero_grad(set_to_none=True)
            logp = forward_logp(model, mouth, args.views)
            loss = F.ctc_loss(logp, target, torch.tensor(len(logp)), torch.tensor(len(target)))
            if not torch.isfinite(loss): continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); optimizer.step()
            total += loss.item()
            if _k % 100 == 0:
                print(f"  epoch {epoch+1} {_k}/{len(order)} loss {total/_k:.3f} ({_time.time()-_t0:.0f}s)", flush=True)
        print(f"epoch {epoch+1}/{args.epochs} CTC loss {total/len(pairs):.3f}", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        state = {n: model.w[n].detach().cpu().contiguous() for n in names}
        save_file(state, str(args.out))
        save_file(state, str(args.out.parent / f"{args.out.stem}-e{epoch+1}{args.out.suffix}"))
    for n in names: model.w[n].requires_grad_(False)
    print(f"saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
