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


def forward_logp(model, mouth):
    """Three-view averaged CTC log-probs, matching reader.visual at inference."""
    streams = []
    for view in crops(mouth):
        x = model._visual_map(prepare_frames(view).to(model.device))
        x = x.flatten(2).mean(-1)
        x = model._linear("encoder.embed.0", x) * sqrt(WIDTH)
        streams.append(model.finish(x, 0))
    features = torch.stack(streams).mean(0)
    return model._linear("ctc.ctc_lo", features).log_softmax(-1)


def load_pairs(folder, model):
    spec = json.loads((folder / "score.json").read_text(encoding="utf-8"))
    lookup = {c: i for i, c in enumerate(model.tokens) if 2 <= i < len(model.tokens) - 1}
    pairs = []
    for take in spec["takes"]:
        label = take["text"]
        if any(c not in lookup for c in label): continue
        mouth = preprocess.video_mouth(folder / take["file"])
        target = torch.tensor([lookup[c] for c in label], dtype=torch.long)
        if len(target) > len(mouth): continue
        pairs.append((mouth, target, label))
    return pairs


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
    cli.add_argument("--train-folder", type=Path, default=DATA / "video_train")
    cli.add_argument("--epochs", type=int, default=6)
    cli.add_argument("--lr", type=float, default=1e-4)
    cli.add_argument("--encoder", action="store_true")
    cli.add_argument("--device", default="auto")
    cli.add_argument("--out", type=Path, default=ADAPT)
    args = cli.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model = load_visual(device)
    prefixes = FRONTEND + (("encoder.encoders.",) if args.encoder else ())
    names = [n for n in model.w if n.startswith(prefixes) and model.w[n].is_floating_point() and "running_" not in n]
    params = []
    for n in names: model.w[n].requires_grad_(True); params.append(model.w[n])
    pairs = load_pairs(args.train_folder, model)
    if not pairs: raise SystemExit("No usable training pairs.")
    print(f"{len(pairs)} clips, {len(params)} trainable tensors, encoder={args.encoder}, device={device}", flush=True)
    optimizer = torch.optim.Adam(params, lr=args.lr)
    for epoch in range(args.epochs):
        order = np.random.default_rng(epoch).permutation(len(pairs)); total = 0.0
        for i in order:
            mouth, target, _ = pairs[i]
            optimizer.zero_grad(set_to_none=True)
            logp = forward_logp(model, mouth)
            loss = F.ctc_loss(logp, target, torch.tensor(len(logp)), torch.tensor(len(target)))
            if not torch.isfinite(loss): continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); optimizer.step()
            total += loss.item()
        print(f"epoch {epoch+1}/{args.epochs} CTC loss {total/len(pairs):.3f}", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_file({n: model.w[n].detach().cpu().contiguous() for n in names}, str(args.out))
    for n in names: model.w[n].requires_grad_(False)
    print(f"saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
