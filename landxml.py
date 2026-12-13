"""قراءة السطح والأليمنت والبروفايل من LandXML (الإحداثيات فيه: شمال ثم شرق)"""
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd


def name(el):
    return el.tag.split("}")[-1]


def find(el, tag):
    return [e for e in el.iter() if name(e) == tag]


def parse(file):
    return ET.fromstring(file.getvalue())


def nums(el):
    return [float(v) for v in el.text.split()]


def xy(el, tag):
    n, e = nums(find(el, tag)[0])[:2]
    return np.array([e, n])


def surfaces(root):
    out = {}
    for i, s in enumerate(find(root, "Surface")):
        pts = [nums(p) for p in find(s, "P")]
        if len(pts) >= 3:
            a = np.array(pts)
            out[s.get("name", f"Surface {i + 1}")] = pd.DataFrame({"x": a[:, 1], "y": a[:, 0], "z": a[:, 2]})
    return out


def alignments(root):
    return {a.get("name", f"Alignment {i + 1}"): a
            for i, a in enumerate(find(root, "Alignment")) if find(a, "CoordGeom")}


def path(align):
    pts = []
    for el in find(align, "CoordGeom")[0]:
        kind = name(el)
        if kind == "Line":
            seg = [xy(el, "Start"), xy(el, "End")]
        elif kind == "Curve":
            a, c, b = xy(el, "Start"), xy(el, "Center"), xy(el, "End")
            a0 = np.arctan2(*(a - c)[::-1])
            a1 = np.arctan2(*(b - c)[::-1])
            sweep = (a1 - a0) % (2 * np.pi)
            if el.get("rot") == "cw":
                sweep -= 2 * np.pi
            r = np.linalg.norm(a - c)
            seg = [c + r * np.array([np.cos(t), np.sin(t)]) for t in a0 + np.linspace(0, sweep, 60)]
        elif kind == "Spiral":  # تقريب لشكل المنحنى الانتقالي
            a, p, b = xy(el, "Start"), xy(el, "PI"), xy(el, "End")
            seg = [(1 - t) ** 2 * a + 2 * t * (1 - t) * p + t ** 2 * b for t in np.linspace(0, 1, 30)]
        else:
            continue
        pts.extend(seg)
    keep = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - keep[-1]) > 0.01:
            keep.append(p)
    return np.array(keep)


def profiles(align):
    """كل بروفايل تصميمي بعد تطبيق المنحنيات الرأسية، بمحطات تبدأ من صفر"""
    start = float(align.get("staStart", 0))
    out = {}
    for i, prof in enumerate(find(align, "ProfAlign")):
        v = [(*nums(e)[:2], float(e.get("length", 0))) for e in prof
             if name(e) in ("PVI", "ParaCurve", "CircCurve")]
        if len(v) < 2:
            continue
        rows = [v[0][:2]]
        for k in range(1, len(v) - 1):
            (s0, z0, _), (s, z, length), (s1, z1, _) = v[k - 1], v[k], v[k + 1]
            if length <= 0:
                rows.append((s, z))
                continue
            g1, g2 = (z - z0) / (s - s0), (z1 - z) / (s1 - s)
            for x in np.linspace(-length / 2, length / 2, 25):
                rows.append((s + x, z + g1 * x + (g2 - g1) * (x + length / 2) ** 2 / (2 * length)))
        rows.append(v[-1][:2])
        df = pd.DataFrame(rows, columns=["station", "z"])
        df["station"] -= start
        out[prof.get("name", f"Profile {i + 1}")] = df
    return out
