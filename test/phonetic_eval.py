"""Phonetics-focused error analysis: nasal-final accuracy and nasal-confusion rate, viseme-group confusion."""
import json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "C:/git/SilentInput/test")
sys.path.insert(0, "C:/git/SilentInput/ml-engine")
import distill
from cnvsr import load_tokens
from eval_student import build_model
from pypinyin import Style, lazy_pinyin

NASAL_MAP = {"an": "N1", "ang": "N1", "en": "N2", "eng": "N2", "in": "N3", "ing": "N3",
             "ian": "N4", "iang": "N4", "uan": "N5", "uang": "N5"}
import viseme as VS


def syll_info(s):
    out = []
    for c in s:
        ini = lazy_pinyin(c, style=Style.INITIALS, strict=False)[0]
        fin = lazy_pinyin(c, style=Style.FINALS, strict=False)[0]
        out.append((c, ini, fin, NASAL_MAP.get(fin)))
    return out


def ed_pairs(a, b):
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            ops.append((a[i - 1], b[j - 1])); i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append((a[i - 1], None)); i -= 1
        else:
            ops.append((None, b[j - 1])); j -= 1
    return ops[::-1]


def metrics(refs, hyps):
    chars = sum(len(r) for r in refs)
    err = 0
    nasal_n = nasal_err = nasal_group_only = 0
    sub_total = viseme_sub = 0
    for r, h in zip(refs, hyps):
        ri, hi = syll_info(r), syll_info(h)
        r_chars = [x[0] for x in ri]
        h_chars = [x[0] for x in hi] if h else []
        ops = ed_pairs(ri, hi)
        for a, b in ops:
            err += 1 if a != b else 0
            if a is not None and a[3] is not None:
                nasal_n += 1
                if a != b:
                    nasal_err += 1
                if b is not None and b[3] == a[3]:
                    # same nasal group (same nucleus+vowel pattern, n/ng merged): ambiguity group
                    if a[0] != b[0]:
                        nasal_group_only += 1
            if a is not None and b is not None and a[0] != b[0]:
                sub_total += 1
                va, vb = VS.COARSE.get(a[1], "Y"), VS.COARSE.get(b[1], "Y")
                if va == vb:
                    viseme_sub += 1
    c = max(chars, 1)
    return {
        "han_cer": round(err * 100 / c, 2), "acc": round((1 - err / c) * 100, 2),
        "nasal_chars": nasal_n, "nasal_err_pct": round(nasal_err * 100 / max(nasal_n, 1), 2),
        "nasal_group_conf_pct": round(nasal_group_only * 100 / max(nasal_err, 1), 2),
        "sub_conf_pct": round(sub_total * 100 / max(err, 1), 2),
        "viseme_group_share_of_sub_pct": round(viseme_sub * 100 / max(sub_total, 1), 2),
    }


def main():
    tokens = load_tokens(Path(r"C:\git\SilentInput\data\checkpoints\char_units.txt"))
    out = {}
    for name, folder, limit in (("male_eval", "video_eval_male", 0), ("train_labeled_100", "video_train100", 100)):
        rows = [r for r in distill.load_rows(folder, tokens) if r["text"]]
        if limit:
            rows = rows[:limit]
        refs = [r["text"] for r in rows]
        # teacher greedy from cache
        th = distill.evaluate_teacher(rows, tokens)
        out.setdefault(name, {})["teacher_greedy"] = metrics(refs, th)
        for tag in ("v2b", "v3b", "v4b"):
            m, ck = build_model(f"C:/git/silentinput-data/student/student-{tag}.pt", "cpu")
            hyps = distill.evaluate(m, rows, tokens, "cpu", batch_size=8)
            out[name][f"student_{tag}"] = metrics(refs, hyps)
        print(name, json.dumps(out[name], ensure_ascii=False, indent=2), flush=True)
    Path(r"C:\git\silentinput-data\phonetic_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
