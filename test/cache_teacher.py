"""用 CNVSR 教师（三取景平均）为缓存口型生成逐帧 CTC log 概率，存 fp16 numpy。

输出：<DATA>/cache/<folder>/teacher/<stem>.npy  shape [T, 4470] float16
用法：python test/cache_teacher.py video_train video_eval [--adapt PATH] [--device cuda]
"""
import argparse, json, time
from math import sqrt
from pathlib import Path

import numpy as np
import torch

import engine_path  # noqa
from engine_path import DATA
from cache_mouths import CACHE, load_index
from cnvsr import WIDTH
from spatial_prefix import crops


@torch.inference_mode()
def teacher_logp(model, mouth):
    streams = []
    for view in crops(mouth):
        cells = model.visual_cells(view)
        x = model._linear("encoder.embed.0", cells.mean(-1)) * sqrt(WIDTH)
        streams.append(model.finish(x, 0))
    features = torch.stack(streams).mean(0)
    return model._linear("ctc.ctc_lo", features).log_softmax(-1).float().cpu().numpy()


def build(folder_name, adapt=None, device="cuda", force=False, limit=0):
    import finetune
    if adapt:
        model = finetune.load_visual(device, adapt)
    else:
        model = finetune.load_visual(device)
    index = load_index(folder_name)
    if index is None:
        raise SystemExit(f"run cache_mouths.py first: {folder_name} not indexed")
    out = CACHE / folder_name / "teacher"
    out.mkdir(parents=True, exist_ok=True)
    rows = index[:limit] if limit else index
    t0 = time.time()
    for i, row in enumerate(rows, 1):
        stem = Path(row["file"]).stem
        dst = out / f"{stem}.npy"
        if dst.is_file() and not force:
            continue
        mouth = np.load(row["npy"])
        logp = teacher_logp(model, mouth).astype(np.float16)
        np.save(dst, logp)
        if i % 10 == 0 or i == len(rows):
            print(f"[{i}/{len(rows)}] {stem} {logp.shape} {time.time()-t0:.0f}s", flush=True)
    print(f"teacher logits -> {out}", flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folders", nargs="+")
    cli.add_argument("--adapt", type=Path, default=None)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--force", action="store_true")
    cli.add_argument("--limit", type=int, default=0)
    args = cli.parse_args()
    for f in args.folders:
        build(f, str(args.adapt) if args.adapt else None, args.device, args.force, args.limit)


if __name__ == "__main__":
    main()
