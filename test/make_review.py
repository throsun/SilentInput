"""Build review sheets (contact sheets + xlsx + html) for the finally selected speakers."""
import json
from pathlib import Path

import cv2
import numpy as np

from engine_path import DATA

D = DATA / "discover"
OUT = D / "review"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    asg = json.loads((D / "speaker_assignment.json").read_text(encoding="utf-8"))
    st = json.loads((D / "screen_state.json").read_text(encoding="utf-8"))
    items = []
    for role in ("eval", "train"):
        key = role + "_speakers"
        for v in asg[key]:
            mid = str(v["mid"])
            rec = st.get(mid, {})
            items.append({
                "n": len(items) + 1, "role": role, "mid": mid, "author": v.get("author", ""),
                "bvid": v.get("bvid", ""), "has_sub": bool(rec.get("has_sub")),
                "title": (rec.get("title") or "")[:60],
                "face": str(D / "faces" / f"{mid}.jpg"),
            })
    (D / "review_items.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    # contact sheets
    cols, rows, cell = 5, 5, 220
    per = cols * rows
    sheets = []
    for s in range(0, len(items), per):
        chunk = items[s:s + per]
        canvas = np.full((rows * cell, cols * cell, 3), 245, np.uint8)
        for k, it in enumerate(chunk):
            r, c = divmod(k, cols)
            p = Path(it["face"])
            if p.is_file():
                im = cv2.imread(str(p))
                if im is not None:
                    sc = min(170.0 / im.shape[0], (cell - 40) / im.shape[1])
                    imr = cv2.resize(im, (int(im.shape[1] * sc), int(im.shape[0] * sc)))
                    y0 = r * cell + 8 + (175 - imr.shape[0]) // 2
                    x0 = c * cell + (cell - imr.shape[1]) // 2
                    canvas[y0:y0 + imr.shape[0], x0:x0 + imr.shape[1]] = imr
            tag = "#%d %s" % (it["n"], it["role"][:1].upper())
            cv2.putText(canvas, tag, (c * cell + 4, r * cell + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (180, 40, 20), 2)
            cv2.putText(canvas, it["mid"], (c * cell + 96, r * cell + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1)
        path = OUT / f"review_{s // per + 1}.jpg"
        cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
        sheets.append(str(path))
    # xlsx
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    wb = Workbook(); ws = wb.active; ws.title = "review"
    cols_name = ["n", "role", "mid", "author", "has_sub", "bvid", "title", "face"]
    ws.append(cols_name)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="2563EB")
    for it in items:
        ws.append([it[k] for k in cols_name])
    for col, w in zip("ABCDEFGH", (6, 8, 16, 20, 8, 14, 56, 40)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"
    wb.save(OUT / "review_list.xlsx")
    # html
    html = ["<html><meta charset='utf-8'><body><h2>SilentInput 100 位男口播 UP 主审核表</h2>",
            "<table border=1 cellspacing=0 cellpadding=4><tr><th>#</th><th>face</th><th>role</th><th>mid</th><th>author</th><th>has_sub</th><th>title</th></tr>"]
    for it in items:
        rel = "file:///" + it["face"].replace("\\", "/")
        html.append(f"<tr><td>{it['n']}</td><td><img src='{rel}' width=110></td><td>{it['role']}</td><td>{it['mid']}</td><td>{it['author']}</td><td>{it['has_sub']}</td><td>{it['title']}</td></tr>")
    html.append("</table></body></html>")
    (OUT / "review.html").write_text("\n".join(html), encoding="utf-8")
    print(json.dumps({"n": len(items), "sheets": sheets, "xlsx": str(OUT / "review_list.xlsx"), "html": str(OUT / "review.html")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
