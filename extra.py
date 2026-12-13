"""حدود الأسفلت واليوتيرنات والإضافات على الفيديو والشيتات"""
import io

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from PIL import Image, ImageDraw, ImageFont


def edges(sec, secsta, d, side):
    """حدود الأسفلت عند أي محطة بالتدريج بين القطاعين"""
    j = int(np.clip(np.searchsorted(secsta, d), 1, len(sec) - 1))
    a, b = sec[j - 1][1][side], sec[j][1][side]
    t = np.clip((d - secsta[j - 1]) / max(secsta[j] - secsta[j - 1], 1e-6), 0, 1)
    if len(a) != len(b):
        return a if t < 0.5 else b
    return [tuple((1 - t) * np.array(p) + t * np.array(q)) for p, q in zip(a, b)]


def openings(sec, text=""):
    """الفتحات: من النص المكتوب، أو الأماكن اللي الأسفلت واصل فيها للمحور من الاتجاهين"""
    if text.strip():
        return [tuple(sorted(map(float, p.split("-")))) for p in text.replace("،", ",").split(",") if "-" in p]
    out, run = [], None
    for sta, pave, _ in sec:
        if pave[1] and pave[-1] and pave[1][0][0] < .05 and pave[-1][0][0] < .05:
            run = [run[0] if run else sta, sta]
        else:
            if run and run[0] > sec[0][0]:
                out.append(tuple(run))
            run = None
    return out


def overlay(img, m, d, info):
    if info["sunset"]:
        img = Image.fromarray((np.asarray(img) * [1.0, .82, .65]).astype(np.uint8))
    g, (W, H) = ImageDraw.Draw(img), img.size
    font = ImageFont.load_default(max(H // 30, 12))

    def text(x, y, s, anchor="lm"):
        g.text((x, y), s, font=font, anchor=anchor, fill="white", stroke_width=2, stroke_fill="black")

    for k, s in enumerate(info["lines"]):
        text(12, 20 + k * H // 22, s)
    text(12, H - 20, f"STA {int(d // 1000)}+{d % 1000:03.0f}")
    if any(a - 120 < d < b for a, b in m["open"]):
        text(W / 2, H // 7, "U-TURN", "mm")
    xy, size = m["xy"], W // 5
    q = (xy - xy.min(0)) / np.ptp(xy, axis=0).max() * size
    q = np.c_[W - size - 12 + q[:, 0], 12 + size - q[:, 1]]
    g.line([tuple(p) for p in q], fill="white", width=3)
    x, y = (np.interp(d, m["sta"], q[:, k]) for k in (0, 1))
    g.ellipse((x - 5, y - 5, x + 5, y + 5), fill="red")
    if info["logo"]:
        logo = info["logo"].copy()
        logo.thumbnail((W // 8, H // 8))
        img.paste(logo, (W - logo.width - 12, H - logo.height - 12), logo)
    return img


def rows(m, a, b, step):
    """لكل محطة: المحطة ثم النقط (اسم، E، N، Z)"""
    stations = sorted({*np.arange(a, b, step), b, *(s for o in m["open"] for s in o if a <= s <= b)})
    for d in stations:
        c = np.array([np.interp(d, m["sta"], m["xy"][:, k]) for k in (0, 1)])
        r = np.array([np.interp(d, m["sta"], m["right"][:, k]) for k in (0, 1)])
        offs = {"CL": 0.0}
        for side, n in ((-1, "L"), (1, "R")):
            e = edges(m["sec"], m["secsta"], d, side)
            if e:
                offs[n + "-IN"], offs[n + "-OUT"] = side * e[0][0], side * e[-1][1]
        pts = {}
        for name, o in offs.items():
            p = c + r * o
            pts[name] = (o, p[0], p[1], float(m["ztop"](p[None])[0]))
        yield float(d), pts, float(m["gl"](c[None])[0])


def quantities(m, a, b):
    """حفر وردم: مسطح كل مثلث من سطح Datum × فرق منسوبه عن الأرض"""
    out = []
    for name, t in m["datum"]:
        mid = t.mean(1)
        s = m["sta"][m["tree"].query(mid[:, :2])[1]]
        t = t[(s >= a) & (s <= b)]
        if not len(t):
            continue
        u, v = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2
        pts = (t + t.mean(1)[:, None]) / 2
        dz = np.nan_to_num(m["gl"](pts[:, :, :2]) - pts[:, :, 2]).mean(1)
        out.append((name, area.sum(), (area * dz.clip(0)).sum(), (area * (-dz).clip(0)).sum()))
    return out


def excel(m, a, b, step, depth, thick):
    wb = Workbook()
    ms = wb.active
    ms.title = "Master Sheet"
    ms.append(["Station", "Design (CL)", "NGL", "Diff", "L width", "R width", "L median", "R median"])
    so, ws = wb.create_sheet("Setting Out"), wb.create_sheet("Work Sheet")
    so.append(["Station", "Point", "Offset", "East", "North", "Elevation"])
    ws.append(["Layer depth below finished level (m)", depth])
    ws.append(["Station", "Row", "L-OUT", "L-IN", "CL", "R-IN", "R-OUT"])
    n = lambda v: None if v != v else round(v, 3)
    areas = []
    for d, p, g in rows(m, a, b, step):
        i = ms.max_row + 1
        get = lambda k, j: p[k][j] if k in p else float("nan")
        lw, rw = abs(get("L-OUT", 0) - get("L-IN", 0)), get("R-OUT", 0) - get("R-IN", 0)
        ms.append([d, n(p["CL"][3]), n(g), f"=B{i}-C{i}", n(lw), n(rw), n(abs(get("L-IN", 0))), n(get("R-IN", 0))])
        areas.append((d, np.nan_to_num(lw) + np.nan_to_num(rw)))
        for name, (o, e, north, z) in p.items():
            so.append([d, name, n(o), n(e), n(north), n(z)])
        r = ws.max_row + 1
        keys = ["L-OUT", "L-IN", "CL", "R-IN", "R-OUT"]
        ws.append([d, "DES.READ"] + [f"={get(k, 3):.3f}-$B$1" if k in p and get(k, 3) == get(k, 3) else None for k in keys])
        ws.append([d, "ACT.READ"])
        ws.append([d, "DIFF"] + [f'=IF(OR({c}{r}="",{c}{r + 1}=""),"",{c}{r + 1}-{c}{r})' for c in "CDEFG"])
        for c in ws[r + 1][:7]:
            c.fill = PatternFill("solid", fgColor="FFF2CC")
    q = wb.create_sheet("Quantities")
    q.append(["Earthwork (to Datum surface)", "Plan area m2", "Cut m3", "Fill m3"])
    for name, area, cut, fill in quantities(m, a, b):
        q.append([name, round(area), round(cut), round(fill)])
    q.append(["TOTAL"] + [f"=SUM({c}2:{c}{q.max_row})" for c in "BCD"])
    area = sum((y[0] - x[0]) * (x[1] + y[1]) / 2 for x, y in zip(areas[:-1], areas[1:]))
    q.append([])
    q.append(["Main road layer", "Area m2", "Thickness m", "Volume m3"])
    for name, t in thick.items():
        i = q.max_row + 1
        q.append([name, round(area), t, f"=B{i}*C{i}"])
    for s in wb:
        s.freeze_panes = "A2"
        for k in "ABCDEFGH":
            s.column_dimensions[k].width = 14
        s["A1"].font = Font(bold=True)
    q.column_dimensions["A"].width = 38
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
