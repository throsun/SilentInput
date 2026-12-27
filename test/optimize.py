import re
from dataclasses import replace
from functools import lru_cache
import engine_path  # noqa
import reader
from causal_rank import LIMIT, MAX_CHARS, MAX_MASKS, context_batch
from consensus import minimum_risk
from phonetic import _readings


def visual(model, mouth, cancel=None, *, pinyin_strength=0.0, **kwargs):
    if not 0.0 <= pinyin_strength < 1.0: raise ValueError("pinyin_strength in [0,1)")
    return reader.visual(model, mouth, cancel, pinyin_strength=pinyin_strength, **kwargs)


@lru_cache(maxsize=8)
def _homophones(tokens_key):
    eos = len(tokens_key) - 1
    readings = _readings(tokens_key[2:eos])
    groups = {}
    for off, r in enumerate(readings): groups.setdefault(int(r), []).append(off + 2)
    return {cid: tuple(groups[int(r)]) for cid, r in zip(range(2, eos), readings)}


def _batch_likelihood(context, texts):
    out, batch, total = [], [], 0
    for t in texts:
        if batch and (len(batch) >= LIMIT or total + len(t) > MAX_MASKS):
            out.extend(context.likelihood(batch)); batch, total = [], 0
        batch.append(t); total += len(t)
    if batch: out.extend(context.likelihood(batch))
    return out


def _prior_scorer(prior): return lambda texts: [prior.log_prior(t) for t in texts]
def _qwen_scorer(context): return lambda texts: _batch_likelihood(context, texts)


def _expand(paths, tokens, alt_table, scorer, *, top_k, max_total, max_candidates):
    if not paths or not paths[0].ids: return list(paths)
    originals = list(paths[:top_k]); seen = {p.ids for p in originals}; lanes = []
    for path in originals:
        for pos, cid in enumerate(path.ids):
            alts = [a for a in alt_table.get(cid, ()) if a != cid]
            if alts: lanes.append((path, pos, alts))
    variants = []; ri = 0
    while len(variants) < max_candidates:
        added = False
        for path, pos, alts in lanes:
            if ri >= len(alts): continue
            ids = path.ids[:pos] + (alts[ri],) + path.ids[pos + 1:]
            if ids not in seen:
                seen.add(ids); variants.append(replace(path, ids=ids)); added = True
                if len(variants) >= max_candidates: break
        if not added: break
        ri += 1
    pool = originals + variants
    texts = ["".join(tokens[i] for i in p.ids) for p in pool]
    if scorer is not None and len(pool) > 1 and all(0 < len(t) <= MAX_CHARS for t in texts):
        scores = scorer(texts)
        order = sorted(range(len(pool)), key=lambda i: -scores[i] / len(texts[i]))
        kept, kept_ids = list(originals), {p.ids for p in originals}
        for i in order:
            if len(kept) >= max_total: break
            if pool[i].ids not in kept_ids: kept.append(pool[i]); kept_ids.add(pool[i].ids)
        return kept
    return pool[:max_total]


def expand_homophones(paths, tokens, scorer=None, *, top_k=6, max_total=24, max_candidates=120):
    return _expand(paths, tokens, _homophones(tuple(tokens)), scorer, top_k=top_k, max_total=max_total, max_candidates=max_candidates)


@lru_cache(maxsize=8)
def _viseme_table(tokens_key):
    from pypinyin import Style, lazy_pinyin
    import viseme
    groups, info = {}, {}
    for i in range(2, len(tokens_key) - 1):
        c = tokens_key[i]
        init = lazy_pinyin(c, style=Style.INITIALS, strict=False)[0]
        fin = lazy_pinyin(c, style=Style.FINALS, strict=False)[0]
        key = (viseme.viseme(init), fin)
        groups.setdefault(key, []).append(i); info[i] = key
    return {i: tuple(groups[k]) for i, k in info.items()}


def expand_viseme(paths, tokens, scorer=None, *, top_k=3, max_total=24, max_candidates=150):
    return _expand(paths, tokens, _viseme_table(tuple(tokens)), scorer, top_k=top_k, max_total=max_total, max_candidates=max_candidates)


@lru_cache(maxsize=8)
def _nasal_table(tokens_key):
    """同声母 + 前后鼻音可合并韵母的候选字（an/ang, en/eng, in/ing, ian/iang, uan/uang 等）。"""
    from pypinyin import Style, lazy_pinyin
    pairs = [("an", "ang"), ("en", "eng"), ("in", "ing"), ("ian", "iang"), ("uan", "uang"), ("un", "ong"), ("vn", "iong")]
    fmap = {}
    for a, b in pairs:
        fmap[a] = (a, b); fmap[b] = (a, b)
    groups, info = {}, {}
    for i in range(2, len(tokens_key) - 1):
        c = tokens_key[i]
        try:
            init = lazy_pinyin(c, style=Style.INITIALS, strict=False)[0]
            fin = lazy_pinyin(c, style=Style.FINALS, strict=False)[0]
        except Exception:
            continue
        key = (init, tuple(fmap.get(fin, (fin,))))
        groups.setdefault(key, []).append(i); info[i] = key
    return {i: tuple(groups[k]) for i, k in info.items()}


def expand_nasal(paths, tokens, scorer=None, *, top_k=4, max_total=24, max_candidates=150):
    return _expand(paths, tokens, _nasal_table(tuple(tokens)), scorer, top_k=top_k, max_total=max_total, max_candidates=max_candidates)


def select(paths, tokens, *, prior=None, prior_weight=0.5, context=None, cancel=None):
    if cancel is not None and cancel.is_set(): raise InterruptedError
    if not paths or not paths[0].ids: return [], [], False
    texts = {}
    for path in paths:
        t = "".join(tokens[i] for i in path.ids)
        if re.fullmatch(r"[一-鿿]{1,128}", t): texts.setdefault(t, path)
    if not texts: return [], [], False
    pool = list(texts.values())[:24]; names = list(texts)[:24]; used = False
    if prior is not None:
        pool = [replace(p, score=p.score + prior_weight * prior.log_prior(t)) for p, t in zip(pool, names)]; used = True
    if context is not None and len(names) > 1 and max(map(len, names)) <= MAX_CHARS and sum(map(len, names)) <= MAX_MASKS:
        pool = context_batch(pool, names, context, cancel=cancel); used = True
    pool = sorted(pool, key=lambda p: -p.score)
    top = ["".join(tokens[i] for i in p.ids) for p in minimum_risk(pool)[:3]]
    return top, names, used


def read(model, mouth, context=None, cancel=None, *, prior=None, prior_weight=0.5,
         pinyin_strength=0.0, homophone=False, viseme=False, nasal=False, top_k=6, max_total=24, **kwargs):
    paths = visual(model, mouth, cancel, pinyin_strength=pinyin_strength, **kwargs)
    scorer = _prior_scorer(prior) if prior is not None else (_qwen_scorer(context) if context is not None else None)
    if viseme: paths = expand_viseme(paths, model.tokens, scorer, top_k=top_k, max_total=max_total)
    if nasal: paths = expand_nasal(paths, model.tokens, scorer, top_k=top_k, max_total=max_total)
    if homophone: paths = expand_homophones(paths, model.tokens, scorer, top_k=top_k, max_total=max_total)
    return select(paths, model.tokens, prior=prior, prior_weight=prior_weight, context=context, cancel=cancel)
