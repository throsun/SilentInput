"""Web test pipeline helpers: sentence-split recognition + pre-use read-aloud calibration."""
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import align_mouth
import audio_align
import distill, optimize, preprocess, reader
from engine_path import DATA
from web_segment import FPS, raw_motion_curve, segment_mouth, segments_from_curve

TEACHER_CONFIGS = ["visual", "prior", "prior_homophone", "prior_pinyin", "prior_viseme", "prior_nasal"]
TIE_PREF = ["prior", "prior_homophone", "prior_nasal", "prior_viseme", "prior_pinyin", "visual"]
GAMMAS = [1.5, 2.0, 2.5]
CALIB_PATH = DATA / "web_calibration.json"


def strip_han(s):
    return "".join(c for c in (s or "") if "\u4e00" <= c <= "\u9fff")


def char_cer(ref, hyp):
    ref, hyp = strip_han(ref), strip_han(hyp)
    n, m = len(ref), len(hyp)
    if n == 0:
        return 1.0, 0, 0
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ref[i - 1] != hyp[j - 1]))
        prev = cur
    d = prev[m]
    return d / n, d, n


def phonetic_scores(ref, hyp):
    """Initial/final/pinyin CER between reference and hypothesis (0 when unavailable)."""
    try:
        from pypinyin import Style, lazy_pinyin
    except Exception:  # noqa: BLE001
        return {}
    ref, hyp = strip_han(ref), strip_han(hyp)
    if not ref:
        return {}
    out = {}
    for key, style in (("pinyin", Style.NORMAL), ("initial", Style.INITIALS), ("final", Style.FINALS)):
        r = [x if x else "0" for c in ref for x in lazy_pinyin(c, style=style, strict=False)]
        h = [x if x else "0" for c in hyp for x in lazy_pinyin(c, style=style, strict=False)]
        n, m = len(r), len(h)
        prev = list(range(m + 1))
        for i in range(1, n + 1):
            cur = [i] + [0] * m
            for j in range(1, m + 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
            prev = cur
        out[key] = round(prev[m] * 100 / max(n, 1), 2)
    return out


def decode(state, config, mouth, strength=0.5, weight=0.5):
    """Run one model on one mouth array. Returns (choices, pool, used, mode_label)."""
    students = state.get("students") or {}
    if students:
        keys = list(students.keys())
        key = config if config in students else keys[0]
        model, epoch = students[key]
        x = torch.from_numpy(np.ascontiguousarray(mouth[:, 4:92, 4:92])).float()
        x = ((x / 255 - 0.421) / 0.165)[None]
        with torch.inference_mode():
            logp = model(x)
        ids = distill.decode_greedy(logp[0].cpu())
        if getattr(model, "arch", "char") == "syllable":
            table, conv = state.get("syllable_table"), state.get("pinyin_converter")
            text = conv.decode_ids(ids, table) if (table is not None and conv is not None) else ""
        else:
            text = "".join(state["tokens"][k] for k in ids)
        lst = [text] if text else []
        return lst, lst, True, f"{key}-ep{epoch}"
    model, lm, prior = state["model"], state.get("lm"), state.get("prior")
    if config == "visual":
        ch, po, us = reader.read(model, mouth, None)
    elif config == "qwen3":
        ch, po, us = reader.read(model, mouth, lm)
    elif config == "pinyin":
        ch, po, us = optimize.read(model, mouth, None, pinyin_strength=strength)
    elif config == "prior":
        ch, po, us = optimize.read(model, mouth, None, prior=prior, prior_weight=weight)
    elif config == "prior_pinyin":
        ch, po, us = optimize.read(model, mouth, None, prior=prior, prior_weight=weight, pinyin_strength=strength)
    elif config == "prior_homophone":
        ch, po, us = optimize.read(model, mouth, None, prior=prior, prior_weight=weight, homophone=True)
    elif config == "prior_viseme":
        ch, po, us = optimize.read(model, mouth, None, prior=prior, prior_weight=weight, viseme=True)
    elif config == "prior_nasal":
        ch, po, us = optimize.read(model, mouth, None, prior=prior, prior_weight=weight, nasal=True)
    elif config == "prior_full":
        ch, po, us = optimize.read(model, mouth, None, prior=prior, prior_weight=weight,
                                   pinyin_strength=strength, homophone=True, viseme=True, nasal=True)
    else:
        raise ValueError(f"unknown config {config}")
    return list(ch), list(po), bool(us), config


def choose_segments(path, mouth):
    """Sentence boundaries: audio VAD first (if the recording has an audio track),
    else raw-frame mouth-motion pauses (works for silent mouthing), else aligned-mouth curve."""
    T = int(len(mouth))
    try:
        wav = audio_align.load_audio(path)
        # 逗号/短停顿也断句：gap>=0.12s 且当前片段>=0.8s 即切；长停顿>=0.30s 必切；超5s在能量谷切
        aseg = audio_align.clause_segments(wav, min_pause=0.12, long_pause=0.30, min_len=0.8, max_len=5.0, max_segments=16)
        if aseg:
            segs = []
            for s0, e0 in aseg:
                a = max(0, int(round((s0 - 0.05) * FPS)))
                b = min(T, int(round((e0 + 0.09) * FPS)))
                if b - a >= int(round(0.30 * FPS)):
                    segs.append((a, b))
            if segs:
                m = []
                for a, b in segs:
                    if m and a - m[-1][1] < int(round(0.05 * FPS)):
                        m[-1] = (m[-1][0], max(m[-1][1], b))
                    else:
                        m.append((a, b))
                if m:
                    return m[:16]
    except Exception:  # noqa: BLE001
        pass
    try:
        sm = raw_motion_curve(path)
        if len(sm) >= 4:
            return segments_from_curve(sm, T)
    except Exception:  # noqa: BLE001
        pass
    return segment_mouth(mouth)


def recognize(state, data, params):
    calib = state.get("calibration") or {}
    config = params.get("config", [None])[0] or calib.get("config") or "prior"
    strength = float(params.get("pinyin", ["0.5"])[0])
    weight = float(params.get("weight", ["0.5"])[0])
    gamma = float(params.get("gamma", [calib.get("gamma", 2.0)])[0])
    tmp = tempfile.NamedTemporaryFile(suffix=".webm", delete=False)
    try:
        tmp.write(data); tmp.close()
        start = time.perf_counter()
        mouth = preprocess.video_mouth(Path(tmp.name), g=gamma)
        segs = choose_segments(Path(tmp.name), mouth)
        results = []
        mode = None
        for a, b in segs:
            ch, po, us, md = decode(state, config, mouth[a:b], strength, weight)
            mode = md
            results.append({"start": round(a / FPS, 2), "end": round(b / FPS, 2),
                            "choices": ch[:3], "top": ch[0] if ch else "",
                            "pool": po[:12], "used": us})
        pool, seen = [], set()
        for r in results:
            for t in r["pool"]:
                if t not in seen:
                    seen.add(t); pool.append(t)
        if len(results) == 1:
            top_choices = results[0]["choices"]
        else:
            joined = "".join(r["top"] for r in results)
            top_choices = [joined] if joined else []
        return {"choices": top_choices, "pool": pool, "used": True, "mode": mode or config,
                "config": config, "gamma": gamma, "frames": int(mouth.shape[0]),
                "n_segments": len(results), "segments": results,
                "ms": round((time.perf_counter() - start) * 1000)}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}
    finally:
        Path(tmp.name).unlink(missing_ok=True)


CALIB_SENTENCES = [
    "春天到了，草绿了，风很轻，我和妹妹骑车去公园散步。",
    "阳光下，小鸟在树上唱歌，花儿开得真好看，鱼儿在水里快乐地游来游去。",
    "中午很热，妈妈买了苹果、鱼和青菜，还煮了鸡蛋，大家吃得很开心。",
    "下午六点放学后，老师讲了一个小熊的故事，大家听得很认真，谢谢老师。",
]


def calibrate(state, data, params):
    """Multi-clip read-aloud calibration (4 easy sentences, all 21 initials + 33 finals + 4 tones).

    Params: ref=<sentence>, idx=<0..total-1>, total=<n>, reset=1 on first sentence.
    Accumulates per-gamma / per-config error counts across sentences; final call selects
    global best gamma + decoder config, saves web_calibration.json and returns the record.
    """
    ref = strip_han(params.get("ref", [""])[0])
    if len(ref) < 3:
        return {"error": "校准需要参考文本 ref（至少 3 个汉字）"}
    total = max(1, int(params.get("total", ["1"])[0] or 1))
    idx = max(0, int(params.get("idx", ["0"])[0] or 0))
    reset = (params.get("reset", ["0"])[0] == "1") or idx == 0 or "calib_acc" not in state
    if reset or state.get("calib_acc", {}).get("total") != total:
        acc = {"total": total, "refs": [], "gamma": {}, "config": {}, "calls": 0}
    else:
        acc = state["calib_acc"]
    config = params.get("config", [None])[0] or (state.get("calibration") or {}).get("config") or "prior"
    students = state.get("students") or {}
    tmp = tempfile.NamedTemporaryFile(suffix=".webm", delete=False)
    try:
        tmp.write(data); tmp.close()
        start = time.perf_counter()
        raw = align_mouth.read_video_mouth(Path(tmp.name))
        std2 = preprocess.standardize(preprocess.gamma(raw, 2.0))
        segs = choose_segments(Path(tmp.name), std2)
        if segs:
            a, b = segs[0][0], segs[-1][1]
            raw = raw[max(0, a - 2):min(len(raw), b + 2)]
        seg_note = f"{len(segs)} 段合并 {a / FPS:.1f}-{b / FPS:.1f}s" if segs else "整段"
        sweep_g, sweep_c = [], []
        if students:
            key = config if config in students else list(students.keys())[0]
            best = (9.0, 2.0)
            for g in GAMMAS:
                mouth = preprocess.standardize(preprocess.gamma(raw, g))
                ch, _, _, _ = decode(state, key, mouth)
                top = ch[0] if ch else ""
                cer, err, n = char_cer(ref, top)
                sweep_g.append({"gamma": g, "cer": round(cer * 100, 2), "errors": err, "chars": n, "top": top})
                if cer < best[0] - 1e-9:
                    best = (cer, g)
            mouth = preprocess.standardize(preprocess.gamma(raw, best[1]))
            ch, _, _, md = decode(state, key, mouth)
            top = ch[0] if ch else ""
            cer_b, err_b, n_b = char_cer(ref, top)
            sweep_c.append({"config": key, "gamma": best[1], "cer": round(cer_b * 100, 2), "errors": err_b,
                            "chars": n_b, "top": top, "phonetic": phonetic_scores(ref, top), "mode": md})
        else:
            best = (9.0, 2.0)
            vis_by_g = {}
            for g in GAMMAS:
                mouth = preprocess.standardize(preprocess.gamma(raw, g))
                ch, _, _, _ = decode(state, "visual", mouth)
                top = ch[0] if ch else ""
                cer, err, n = char_cer(ref, top)
                vis_by_g[g] = {"config": "visual", "gamma": g, "cer": round(cer * 100, 2),
                               "errors": err, "chars": n, "top": top, "phonetic": phonetic_scores(ref, top)}
                sweep_g.append({"gamma": g, "cer": round(cer * 100, 2), "errors": err, "chars": n, "top": top})
                if cer < best[0] - 1e-9:
                    best = (cer, g)
            bg = best[1]
            mouth = preprocess.standardize(preprocess.gamma(raw, bg))
            sweep_c = [vis_by_g[bg]]
            for cfg in TEACHER_CONFIGS:
                if cfg == "visual":
                    continue
                ch, _, _, _ = decode(state, cfg, mouth)
                top = ch[0] if ch else ""
                cer, err, n = char_cer(ref, top)
                sweep_c.append({"config": cfg, "gamma": bg, "cer": round(cer * 100, 2),
                                "errors": err, "chars": n, "top": top, "phonetic": phonetic_scores(ref, top)})
        for r in sweep_g:
            slot = acc["gamma"].setdefault(str(r["gamma"]), {"err": 0, "chars": 0, "sent": 0})
            slot["err"] += r["errors"]; slot["chars"] += r["chars"]; slot["sent"] += 1
        for r in sweep_c:
            slot = acc["config"].setdefault(r["config"], {"err": 0, "chars": 0, "sent": 0})
            slot["err"] += r["errors"]; slot["chars"] += r["chars"]; slot["sent"] += 1
        acc["refs"].append(ref)
        acc["calls"] += 1
        elapsed = round((time.perf_counter() - start) * 1000)
        if acc["calls"] < total and idx < total - 1:
            state["calib_acc"] = acc
            return {"partial": True, "done": acc["calls"], "next_idx": idx + 1, "total": total,
                    "idx": idx, "cer": round(best[0] * 100, 2), "sweep_gamma": sweep_g,
                    "sweep_config": sweep_c, "segment_note": seg_note, "elapsed_ms": elapsed}
        # final: aggregate across all sentences
        agg_g = {g: {"gamma": float(g), "cer": round(v["err"] * 100 / max(v["chars"], 1), 2),
                     "errors": v["err"], "chars": v["chars"]} for g, v in acc["gamma"].items()}
        agg_c = {c: {"config": c, "cer": round(v["err"] * 100 / max(v["chars"], 1), 2),
                     "errors": v["err"], "chars": v["chars"]} for c, v in acc["config"].items()}
        g_list = [agg_g[k] for k in sorted(agg_g, key=lambda x: float(x))]
        bg_final = min(g_list, key=lambda r: r["cer"])["gamma"] if g_list else 2.0
        c_list = sorted(agg_c.values(), key=lambda r: (r["cer"], TIE_PREF.index(r["config"]) if r["config"] in TIE_PREF else 99))
        best_c = c_list[0] if c_list else {"config": config, "cer": 0.0, "errors": 0, "chars": 0}
        rec = {"gamma": bg_final, "config": best_c["config"], "ref": "；".join(acc["refs"]),
               "top": "", "cer": best_c["cer"], "errors": best_c["errors"], "chars": best_c["chars"],
               "phonetic": {}, "sweep_gamma": g_list, "sweep_config": c_list,
               "sentences": acc["refs"], "sentence_count": acc["calls"], "segment_note": seg_note,
               "elapsed_ms": elapsed, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        state["calibration"] = rec
        state.pop("calib_acc", None)
        CALIB_PATH.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        return rec
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}
    finally:
        Path(tmp.name).unlink(missing_ok=True)
