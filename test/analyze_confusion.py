import argparse, json
from collections import Counter
from pathlib import Path
import engine_path  # noqa
from engine_path import DATA
import finetune, preprocess, reader
from pypinyin import Style, lazy_pinyin


def align(ref, hyp):
    n, m = len(ref), len(hyp)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0] = i
    for j in range(m+1): dp[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+(ref[i-1] != hyp[j-1]))
    ops = []; i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1]+(ref[i-1] != hyp[j-1]):
            ops.append((ref[i-1], hyp[j-1])); i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i-1][j]+1:
            ops.append((ref[i-1], "")); i -= 1
        else:
            ops.append(("", hyp[j-1])); j -= 1
    return ops[::-1]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path, default=DATA / "video_eval")
    cli.add_argument("--adapt", action="store_true")
    cli.add_argument("--limit", type=int, default=0)
    args = cli.parse_args()
    model = finetune.load_visual("cpu", finetune.ADAPT if args.adapt else None)
    spec = json.loads((args.folder / "score.json").read_text(encoding="utf-8"))
    takes = spec["takes"][: args.limit] if args.limit else spec["takes"]
    initial_conf, syllable_conf, initial_total = Counter(), Counter(), Counter()
    for take in takes:
        mouth = preprocess.video_mouth(args.folder / take["file"])
        choices, _, _ = reader.read(model, mouth, None)
        if not choices: continue
        ref, hyp = take["text"], choices[0]
        ri = lazy_pinyin(ref, style=Style.INITIALS, strict=False); hi = lazy_pinyin(hyp, style=Style.INITIALS, strict=False)
        for a, b in align(ri, hi):
            if a: initial_total[a] += 1
            if a and b and a != b: initial_conf[(a, b)] += 1
        rs = lazy_pinyin(ref, style=Style.NORMAL); hs = lazy_pinyin(hyp, style=Style.NORMAL)
        for a, b in align(rs, hs):
            if a and b and a != b: syllable_conf[(a, b)] += 1
    print("=== TOP INITIAL CONFUSIONS ref->pred ===")
    for (a, b), c in initial_conf.most_common(25): print(f"  {a:4s} -> {b:4s}  {c}")
    print("=== INITIAL ERROR RATE ===")
    err = Counter()
    for (a, b), c in initial_conf.items(): err[a] += c
    for a, tot in initial_total.most_common():
        if tot >= 3: print(f"  {a:4s} {err[a]}/{tot} = {err[a]*100//tot}%")


if __name__ == "__main__":
    main()
