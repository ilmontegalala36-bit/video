"""استخراج توقيع: نقط E, N, Z لأي عنصر"""
import numpy as np
import pandas as pd
import streamlit as st

from extra import edges

MAIN, NJ, UT = "الطريق الرئيسي", "النيوجرسي", "اليوتيرنات"


def geometry(m, item):
    """المحطات، المسار، اتجاه اليمين، القطاعات، محطاتها، سطح المنسوب"""
    if item in m["geo"]:
        return (*m["geo"][item], m["rz2"])
    return m["sta"], m["xy"], m["right"], m["sec"], m["secsta"], m["rz"]


def at(g, d):
    ls, P, R = g[:3]
    return tuple(np.array([np.interp(d, ls, V[:, k]) for k in (0, 1)]) for V in (P, R))


def barrier_offsets(m, d):
    l, r = (edges(m["sec"], m["secsta"], d, s) for s in (-1, 1))
    if not (l and r):
        return {}
    l, r = l[0][0], r[0][0]
    if l + r < 1.3:
        return {"NJ": (r - l) / 2}
    return {"NJ-L": .305 - l, "NJ-R": r - .305}


def level(tri, p):
    """المنسوب من مثلثات سطح التصميم نفسها، وفاضي لو النقطة برة السطح"""
    a, u, v = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    ok = np.abs(det) > 1e-9
    a, u, v, det = a[ok], u[ok], v[ok], det[ok]
    w = p - a[:, :2]
    s = (w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]) / det
    t = (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / det
    hit = (s >= -.002) & (t >= -.002) & (s + t <= 1.002)
    return float((a[:, 2] + s * u[:, 2] + t * v[:, 2])[hit].max()) if hit.any() else np.nan


def points(m, item, stations, extra, with_edges):
    g = geometry(m, item)
    for d in stations:
        offs = {}
        if item == NJ:
            if any(a - 1.5 < d < b + 1.5 for a, b in m["open"]):
                continue
            offs = barrier_offsets(m, d)
        else:
            if with_edges:
                offs["CL"] = 0.0
                for side, n in ((-1, "L"), (1, "R")):
                    for k, (i, o) in enumerate(edges(g[3], g[4], d, side), 1):
                        offs[f"{n}{k}-IN"], offs[f"{n}{k}-OUT"] = side * i, side * o
            offs.update({f"OFF{o:+g}": o for o in extra})
        yield from ((d, code, o) for code, o in offs.items())


def table(m, item, rows, depth):
    g, out = geometry(m, item), []
    for n, (d, code, o) in enumerate(rows, 1):
        c, r = at(g, d)
        p = c + r * o
        z = level(m["toptri"], p) - depth
        out.append((n, round(p[0], 3), round(p[1], 3), None if np.isnan(z) else round(z, 3),
                    f"{code}_{int(d // 1000)}+{d % 1000:06.2f}"))
    return pd.DataFrame(out, columns=["Point", "E", "N", "Z", "Code"])


def ui(m):
    st.header("استخراج توقيع")
    item = st.selectbox("العنصر", [MAIN, NJ, UT, *m["geo"]])
    end = float(geometry(m, item)[0][-1])
    depth = st.number_input("عمق الطبقة تحت المنسوب النهائي (م)", 0.0, 5.0, 0.0, 0.01, key="sd")
    if item == UT:
        rows = []
        for k, (a, b) in enumerate(m["open"], 1):
            for tag, d in (("START", max(a - 1.5, 0)), ("END", min(b + 1.5, end))):
                rows += [(d, f"U{k}-{tag}-{c}", o) for c, o in {"CL": 0.0, **barrier_offsets(m, d)}.items()]
    else:
        a = st.number_input("من محطة (م)", 0.0, end, 0.0, key="sa" + item)
        b = st.number_input("إلى محطة (م)", 0.0, end, min(end, 200.0), key="sb" + item)
        step = st.number_input("كل كام متر", 1.0, 100.0, 10.0)
        with_edges, extra = True, []
        if item != NJ:
            with_edges = st.checkbox("المحور وحدود الأسفلت", True)
            text = st.text_input("أوفستات إضافية (م) - يمين موجب وشمال سالب، مثال: -12, 3.5")
            try:
                extra = [float(v) for v in text.replace("،", ",").split(",") if v.strip()]
            except ValueError:
                st.error("اكتب الأوفست أرقام بينها فاصلة")
        stations = sorted({*np.arange(a, b, step), b}) if b >= a else []
        rows = points(m, item, stations, extra, with_edges)
    df = table(m, item, rows, depth)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("نزّل CSV للتوتال ستيشن", df.to_csv(index=False), "stakeout.csv", "text/csv")
    if df["Z"].isna().any():
        st.warning("فيه نقط برة سطح التصميم، منسوبها سايبه فاضي.")

    st.subheader("من إحداثي إلى محطة وأوفست")
    e = st.number_input("E", value=0.0, format="%.3f")
    n = st.number_input("N", value=0.0, format="%.3f")
    if e and n and item not in (NJ, UT):
        g = geometry(m, item)
        ls, P, R = g[:3]
        q = np.array([e, n])
        i = int(np.argmin(((P - q) ** 2).sum(1)))
        ahead = np.array([-R[i, 1], R[i, 0]])
        d = float(np.clip(ls[i] + (q - P[i]) @ ahead, 0, end))
        c, r = at(g, d)
        st.success(f"محطة {d:.2f} - أوفست {(q - c) @ r:+.3f} م")
        if np.linalg.norm(q - c) > 200:
            st.warning("النقطة بعيدة أكتر من 200 م عن العنصر، راجع الإحداثي.")
