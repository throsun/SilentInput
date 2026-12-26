import json, sys
from pathlib import Path

sys.path.insert(0, "C:/git/SilentInput/test")
import screen_speakers as ss

D = Path(r"C:\git\silentinput-data\discover")
st = json.loads((D / "screen_state.json").read_text(encoding="utf-8"))
bp = D / "screen_state_b.json"
cp = D / "screen_state_c.json"
dp = D / "screen_state_d.json"
if bp.is_file() or cp.is_file() or dp.is_file():
    added = 0
    for extra in (bp, cp, dp):
        if not extra.is_file():
            continue
        sb = json.loads(extra.read_text(encoding="utf-8"))
        for mid, rec in sb.items():
            if mid not in st:
                st[mid] = rec
                added += 1
    (D / "screen_state.json").write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
    print("merged from b/c:", added, flush=True)
gm = json.loads((D / "gender_manual.json").read_text(encoding="utf-8"))
for m, g in gm.items():
    if m in st:
        st[m]["gender"] = g
unk = sorted([v for v in st.values() if v.get("status") == "probe_ok" and not v.get("gender")],
             key=lambda v: str(v["mid"]))
items = [(v["mid"], v.get("author", ""), v.get("face")) for v in unk]
sheets = ss.make_sheets(items)
mapping = []
for i, v in enumerate(unk, 1):
    mapping.append({"n": i, "mid": v["mid"], "author": v.get("author", ""), "title": (v.get("title") or "")[:30],
                    "has_sub": bool(v.get("has_sub")), "face_hr": v.get("face_hr")})
(D / "sheets" / "unknown_items.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
print("unknown", len(unk), "probe_ok", sum(1 for v in st.values() if v.get("status") == "probe_ok"),
      "state", len(st), "sheets", [s["path"] for s in sheets], flush=True)
