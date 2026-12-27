"""VALLR-style intermediate syllable representation for the distilled student.

Student predicts a sequence of toneless Mandarin syllables (399 classes from the
CNVSR char vocabulary via pypinyin) instead of 4470 characters; a lightweight
pinyin->hanzi decoder built on the existing character trigram prior (NGramPrior)
turns the syllable sequence back into Chinese text.

Functions:
  build_table(tokens)            -> syllable table (syllables, token->syllable id 1..S)
  teacher_class_map(tokens, tab) -> [V-1] long tensor mapping teacher classes to 0-based syllable index (-1 = ignore)
  PinyinConverter(prior)         -> beam-search pinyin -> hanzi decoding
"""
import json, math
from pathlib import Path

import torch
from pypinyin import Style, pinyin

from prior import BOS, EOS, LAMBDA


def char_syllable(ch):
    """Primary toneless pinyin syllable of one character, or None."""
    try:
        rs = pinyin(ch, style=Style.NORMAL, strict=False, heteronym=True)
        r = rs[0] if rs else []
        if isinstance(r, str):
            r = [r]
        for s in r:
            s = (s or "").lower()
            if s.isascii() and s.isalpha():
                return s
    except Exception:
        pass
    return None


def build_table(tokens, cache_path=None):
    """Syllable table for the CNVSR character vocabulary (tokens[2:-1] are real chars)."""
    if cache_path is not None and Path(cache_path).is_file():
        d = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        if len(d.get("tok2syl", [])) == len(tokens):
            return d
    tok2syl = [0] * len(tokens)
    chars = tokens[2:-1]
    pairs = [(2 + i, char_syllable(c)) for i, c in enumerate(chars)]
    syls = sorted({s for _, s in pairs if s})
    s2i = {s: i + 1 for i, s in enumerate(syls)}  # 1..S, 0 = blank
    for ti, s in pairs:
        if s:
            tok2syl[ti] = s2i[s]
    table = {"syllables": syls, "n": len(syls), "tok2syl": tok2syl}
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")
    return table


def teacher_class_map(tokens, table):
    """Map teacher non-blank class index (logp[..., 1:], class j = token id j+1) to 0-based syllable id (-1 = ignore)."""
    V = len(tokens)
    tok2syl = table["tok2syl"]
    m = [-1] * (V - 1)
    for j in range(V - 1):
        tid = j + 1
        if 2 <= tid < V - 1:
            sid = tok2syl[tid]
            if sid > 0:
                m[j] = sid - 1
    return torch.tensor(m, dtype=torch.long)


def syll_mapping(tokens, table):
    """[V] long tensor: token id -> syllable id (1..S), 0 for blank/unk/eos; usable for labels."""
    return torch.tensor(table["tok2syl"], dtype=torch.long)


def greedy_ids(logp):
    """logp [T, C] -> collapsed non-blank ids (excluding 0)."""
    ids = logp.argmax(-1).tolist()
    out, prev = [], -1
    for i in ids:
        if i != prev:
            if i != 0:
                out.append(i)
            prev = i
    return out


class PinyinConverter:
    """Candidate characters per syllable + char-trigram beam search using the existing NGramPrior."""

    def __init__(self, prior, tokens=None, topk_max=24, cache_path=None):
        self.prior = prior
        self.topk_max = topk_max
        cands = None
        if cache_path is not None and Path(cache_path).is_file():
            try:
                cands = json.loads(Path(cache_path).read_text(encoding="utf-8"))
            except Exception:
                cands = None
        if cands is None:
            chars = [c for c in prior.uni if "\u4e00" <= c <= "\u9fff"]
            if tokens:
                known = set(chars)
                chars += [c for c in tokens[2:-1] if c not in known and "\u4e00" <= c <= "\u9fff"]
            reads = pinyin("".join(chars), style=Style.NORMAL, strict=False, heteronym=True)
            bucket = {}
            for c, rs in zip(chars, reads):
                if isinstance(rs, str):
                    rs = [rs]
                w = float(prior.uni.get(c, 0.0)) + (0.5 if tokens and c in tokens else 0.0)
                for s in set(x.lower() for x in rs if x):
                    bucket.setdefault(s, []).append((w, c))
            cands = {}
            for s, lst in bucket.items():
                lst.sort(key=lambda x: (-x[0], x[1]))
                cands[s] = [c for _, c in lst[:topk_max]]
            if cache_path is not None:
                Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
                Path(cache_path).write_text(json.dumps(cands, ensure_ascii=False), encoding="utf-8")
        self.cands = cands
        self._step_cache = {}

    def _step(self, pp, p, c):
        pr = self.prior
        p1 = pr._p1(c)
        p2 = pr._p2(p, c, p1)
        p3 = pr._p3(pp, p, c, p2)
        l3, l2, l1 = LAMBDA
        return math.log(l3 * p3 + l2 * p2 + l1 * p1)

    def decode(self, syllables, beam=24, topk=12):
        """syllables: list[str] -> Chinese text ('' if nothing decoded)."""
        states = [(0.0, BOS, BOS, "")]
        for syl in syllables:
            cs = self.cands.get(syl)
            if not cs:
                continue  # unknown syllable: skip, keep beam
            cs = cs[:topk]
            nxt = []
            for score, pp, p, text in states:
                for c in cs:
                    nxt.append((score + self._step(pp, p, c), p, c, text + c))
            nxt.sort(key=lambda x: (-x[0], x[3]))
            states = nxt[:beam]
        if not states:
            return ""
        # append EOS
        best, bscore = "", -1e30
        for score, pp, p, text in states:
            s = score + self._step(pp, p, EOS)
            if s > bscore:
                bscore, best = s, text
        return best

    def decode_ids(self, syl_ids, table, beam=24, topk=12):
        syls = [table["syllables"][i - 1] for i in syl_ids if 1 <= i <= table["n"]]
        return self.decode(syls, beam, topk)
