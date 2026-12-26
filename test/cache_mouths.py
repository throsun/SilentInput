"""缓存 preprocess.video_mouth 的结果（96x96 uint8, 25fps），避免各训练脚本重复做视频解码/人脸对齐。

输出：<DATA>/cache/<folder>/<stem>.npy + index.json
"""
import argparse, json
from pathlib import Path

import engine_path  # noqa
from engine_path import DATA
import numpy as np
import preprocess

CACHE = DATA / "cache"


def _work(args):
    folder, gamma, force, i, total, row = args
    name = row["file"]; stem = Path(name).stem
    out = CACHE / folder.name
    dst = out / f"{stem}.npy"
    if force or not dst.is_file():
        try:
            mouth = preprocess.video_mouth(folder / name, gamma)
            np.save(dst, mouth)
            return f"[{i}/{total}] {name} -> {mouth.shape}"
        except Exception as exc:  # noqa: BLE001
            return f"[{i}/{total}] SKIP {name} {type(exc).__name__}"
    return f"[{i}/{total}] {name} cached"


def cache_folder(folder: Path, gamma=2.0, force=False, jobs=1):
    spec = json.loads((folder / "score.json").read_text(encoding="utf-8"))
    out = CACHE / folder.name
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.json"
    takes = spec["takes"]
    tasks = [(folder, gamma, force, i, len(takes), row) for i, row in enumerate(takes, 1)]
    if jobs <= 1:
        for t in tasks:
            print(_work(t), flush=True)
    else:
        import multiprocessing as mp
        with mp.Pool(jobs) as pool:
            for msg in pool.imap_unordered(_work, tasks):
                print(msg, flush=True)
    index = []
    for row in takes:
        npy = out / f"{Path(row['file']).stem}.npy"
        if npy.is_file():
            index.append({"file": row["file"], "npy": str(npy), "text": row["text"]})
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"index -> {index_path} ({len(index)} takes)", flush=True)
    return index


def load_index(folder_name: str):
    p = CACHE / folder_name / "index.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folders", nargs="+", type=Path, default=[DATA / "video_eval", DATA / "video_train"])
    cli.add_argument("--gamma", type=float, default=2.0)
    cli.add_argument("--force", action="store_true")
    cli.add_argument("--jobs", type=int, default=1)
    args = cli.parse_args()
    for folder in args.folders:
        print(f"== cache_folder {folder} ==", flush=True)
        cache_folder(folder, args.gamma, args.force, args.jobs)


if __name__ == "__main__":
    main()
