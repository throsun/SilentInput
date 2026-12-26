import json, re, sys
from pathlib import Path

sys.path.insert(0, "C:/git/SilentInput/test")
import screen_speakers as ss

D = Path(r"C:\git\silentinput-data\discover")
st = json.loads((D / "screen_state.json").read_text(encoding="utf-8"))
cand = json.loads((D / "speaker_candidates.json").read_text(encoding="utf-8"))["speakers"]
by_mid = {str(s["mid"]): s for s in cand}
log = Path(r"C:\git\silentinput-data\logs\screen_5.log").read_text(encoding="utf-8", errors="ignore")
pat = re.compile(r"^\s+(probe_ok|rejected)\s+(\d+)\s+(.*?)\s+fail=(\S*)\s+face=(\S+)\s+cuts=(\S+)", re.M)
added = 0
for m in pat.finditer(log):
    status, mid, author, fail, face, cuts = m.groups()
    if mid in st:
        continue
    sp = by_mid.get(mid, {})
    v = (sp.get("videos") or [{}])[0]
    rec = {"mid": int(mid), "author": author or sp.get("author", ""), "bvid": v.get("bvid"), "title": v.get("title", "")}
    added += 1
    if status == "probe_ok":
        rec.update({
            "status": "probe_ok",
            "face_frac": float(face) if face not in ("-", "") else None,
            "cuts_per_min": float(cuts) if cuts not in ("-", "") else None,
            "has_sub": (ss.RAW / f"{v.get('bvid')}.ai-zh.srt").is_file(),
            "face": str(D / "faces" / f"{mid}.jpg"),
        })
    else:
        rec.update({"status": "rejected", "fail": fail or "profile"})
    st[mid] = rec
(D / "screen_state.json").write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
gm = json.loads((D / "gender_manual.json").read_text(encoding="utf-8"))
for m2, g in gm.items():
    if m2 in st:
        st[m2]["gender"] = g
unk = sorted([v for v in st.values() if v.get("status") == "probe_ok" and not v.get("gender")],
             key=lambda v: int(v["mid"]) if str(v["mid"]).isdigit() else str(v["mid"]))
print("rebuilt +", added, "state", len(st), "probe_ok", sum(1 for v in st.values() if v.get("status") == "probe_ok"), "unknown", len(unk))
items = [(v["mid"], v.get("author", ""), v.get("face")) for v in unk]
sheets = ss.make_sheets(items)
print(json.dumps({"sheets": [{"path": s["path"], "n": len(s["items"])} for s in sheets],
                  "items": [{"n": i + 1, "mid": v["mid"], "author": v.get("author", "")} for i, v in enumerate(unk)]}, ensure_ascii=False))
