import tempfile
import imageio.v2 as imageio
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import cKDTree
import extra as ex
import landxml as lx
import scene
import stake

LANE = 3.65
# مقطع حاجز نيوجرسي (إزاحة، ارتفاع)
NJ = [(-.305, 0), (-.305, .075), (-.18, .33), (-.075, .81), (.075, .81), (.18, .33), (.305, .075), (.305, 0)]


def surface(s):
    ids, pts = {}, []
    for p in lx.find(s, "P"):
        n, e, z = lx.nums(p)[:3]
        ids[p.get("id")] = len(pts)
        pts.append((e, n, z))
    faces = [[ids[k] for k in f.text.split()[:3]] for f in lx.find(s, "F") if f.get("i") != "1"]
    return np.array(pts), np.array(faces, int).reshape(-1, 3)


def sections(corridor, road):
    """لكل قطاع: المحطة، حدود الأسفلت يمين وشمال، وأبعد نقطة في القطاع"""
    key = road.replace(" ", "_")
    out = []
    for a in lx.find(corridor, "Alignment"):
        if a.get("name").replace(" ", "_") != key:
            continue
        for c in lx.find(a, "CrossSect"):
            pave, ext = {1: [], -1: []}, {1: 3.0, -1: 3.0}
            for d in lx.find(c, "DesignCrossSectSurf"):
                off = [float(p.text.split()[0]) for p in lx.find(d, "CrossSectPnt")]
                if not off:
                    continue
                side = -1 if d.get("side") == "left" or np.mean(off) < 0 else 1
                reach = np.abs(off)
                ext[side] = max(ext[side], reach.max())
                if d.get("name") == "Pave1" and reach.max() - reach.min() > 0.5:
                    pave[side].append((reach.min(), reach.max()))
            if len(c):
                out.append((float(c.get("sta")), {k: sorted(set(v)) for k, v in pave.items()}, ext))
    return sorted(out, key=lambda r: r[0])


@st.cache_resource(show_spinner="بيقرا الملفات ويبني الموديل، استنى شوية")
def build(ngl_file, align_file, cor_file, road, cell, uturns=""):
    A, C = lx.parse(align_file), lx.parse(cor_file)
    line = lx.path(lx.alignments(A)[road])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    sta = np.r_[np.arange(0, s[-1], 3.0), s[-1]]
    xy = np.c_[np.interp(sta, s, line[:, 0]), np.interp(sta, s, line[:, 1])]
    tan = np.gradient(xy, axis=0)
    tan /= np.linalg.norm(tan, axis=1)[:, None]
    right = np.c_[tan[:, 1], -tan[:, 0]]
    tree = cKDTree(xy)
    sec = sections(C, road)
    secsta = np.array([r[0] for r in sec])

    def section_at(d):
        return sec[min(np.searchsorted(secsta, d), len(sec) - 1)]

    surfs = {x.get("name"): x for x in lx.find(C, "Surface")}
    tops = [n for n in surfs if "TOP" in n.upper() or "TOOP" in n.upper()]
    done = {n.split("_-")[0] for n in tops} | {"ENTRY-02"}
    use = tops + [n for n in surfs if n not in tops and n.split("_-")[0] not in done]

    tris, cols, bias, roadpts, top_pts, roadpts_z = [], [], [], [], [], []
    norm = lambda n: "".join(ch for ch in n.lower() if ch.isalnum())
    found = "، ".join(surfs) or "مفيش"
    if not tops:
        raise ValueError(f"ملف الكوريدور (الخانة التالتة) مفيهوش سطح Top. الأسطح الموجودة: {found}")
    main_tops = [n for n in tops if norm(n).startswith(norm(road))]
    if not main_tops:
        raise ValueError(f"الطريق المختار '{road}' مالوش سطح Top. اختار طريق تاني من القايمة. الأسطح الموجودة: {found}")
    if not sec:
        raise ValueError(f"مفيش قطاعات للطريق '{road}' في ملف الكوريدور.")
    main_key = road.replace(" ", "_").lower()
    datum = [(n, p[f]) for n, x in surfs.items() if "DATUM" in n.upper() for p, f in [surface(x)] if len(f)]
    for name in use:
        p, f = surface(surfs[name])
        if not len(f):
            continue
        t = p[f]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        flat = np.abs(n[:, 2]) / (np.linalg.norm(n, axis=1) + 1e-9) > 0.99
        color = np.where(flat[:, None], (62, 64, 70), (176, 148, 104))
        if name in main_tops:
            top_pts.append(p)
            mid = t[:, :, :2].mean(1)
            i = tree.query(mid)[1]
            off = ((mid - xy[i]) * right[i]).sum(1)
            for j in np.where(flat)[0]:
                pave = section_at(sta[i[j]])[1][1 if off[j] >= 0 else -1]
                if not any(a <= abs(off[j]) <= b for a, b in pave):
                    color[j] = (150, 140, 118)
        else:
            roadpts.append(p[:, :2])
            if name in tops:
                roadpts_z.append(p)
        tris.append(t)
        cols.append(color)
        bias.append(np.zeros(len(t)))

    top = np.vstack(top_pts)
    zl = LinearNDInterpolator(top[:, :2], top[:, 2])
    zn = NearestNDInterpolator(top[:, :2], top[:, 2])

    def ztop(q):
        z = zl(q)
        return np.where(np.isnan(z), zn(q), z)

    extra, ecol, ebias = [], [], []

    def quad(a, b, c, d, color, pr):
        extra.extend([(a, b, c), (a, c, d)])
        ecol.extend([color] * 2)
        ebias.extend([pr] * 2)

    zc = ztop(xy)
    opened = ex.openings(sec, uturns)
    inside = lambda d: any(a - 1.5 <= d <= b + 1.5 for a, b in opened)

    def edge(d, side):
        return ex.edges(sec, secsta, d, side)

    # داخل الفتحة: الحارات تكمل على نفس الحد الداخلي اللي قبلها وبعدها
    inner = {}
    for side in (1, -1):
        v = np.array([e[0][0] if (e := edge(d, side)) else np.nan for d in sta])
        ok = ~np.isnan(v) & ~np.array([inside(d) for d in sta])
        inner[side] = np.where(np.isnan(v), np.nan, np.interp(sta, sta[ok], v[ok]))

    def line_quad(P, R, i, o1, o2, color, z=ztop):
        q = np.array([P[i] + R[i] * (o1 - .09), P[i + 1] + R[i + 1] * (o2 - .09),
                      P[i + 1] + R[i + 1] * (o2 + .09), P[i] + R[i] * (o1 + .09)])
        quad(*np.c_[q, z(q) + 0.04], color, -6)

    def barrier(i, o1, o2):
        def bar(j, o, dx, h):
            return np.r_[xy[j] + right[j] * (o + dx), zc[j] + h]
        for (x1, h1), (x2, h2) in zip(NJ[:-1], NJ[1:]):
            quad(bar(i, o1, x1, h1), bar(i + 1, o2, x1, h1), bar(i + 1, o2, x2, h2), bar(i, o1, x2, h2), (205, 205, 198), -4)

    for i in range(len(sta) - 1):
        l0, l1, r0, r1 = inner[-1][i], inner[-1][i + 1], inner[1][i], inner[1][i + 1]
        bow = any(abs(sta[i] - (a + b) / 2) < 46 for a, b in opened)
        if not (bow or inside(sta[i]) or inside(sta[i + 1]) or np.isnan(l0 + l1 + r0 + r1)):
            if l0 + r0 < 1.3:  # الجزيرة أضيق من حاجزين
                barrier(i, (r0 - l0) / 2, (r1 - l1) / 2)
            else:
                barrier(i, .305 - l0, .305 - l1)
                barrier(i, r0 - .305, r1 - .305)
        for side in (1, -1):
            a, b = edge(sta[i], side), edge(sta[i + 1], side)
            if not a or len(a) != len(b):
                continue
            opening = inside(sta[i]) or inside(sta[i + 1])
            for k, ((in0, out0), (in1, out1)) in enumerate(zip(a, b)):
                if k == 0:
                    in0, in1 = inner[side][i], inner[side][i + 1]
                    if not opening:
                        line_quad(xy, right, i, side * (in0 + .3), side * (in1 + .3), (245, 195, 40))
                elif not opening:
                    line_quad(xy, right, i, side * (in0 + .15), side * (in1 + .15), (245, 245, 245))
                line_quad(xy, right, i, side * (out0 - .15), side * (out1 - .15), (245, 245, 245))
                if i % 4 == 0:
                    for off in np.arange(in0 + .3 + LANE, out0 - 2, LANE):
                        line_quad(xy, right, i, side * off, side * off, (245, 245, 245))

    # تخطيط الوصلات على حدود أسفلتها، من غير ما يعدي على أسفلت الرئيسي
    every = np.vstack([p for p in roadpts_z] + [top])
    zl2, zn2 = LinearNDInterpolator(every[:, :2], every[:, 2]), NearestNDInterpolator(every[:, :2], every[:, 2])
    z2 = lambda q: np.where(np.isnan(v := zl2(q)), zn2(q), v)

    def on_main(p):
        d, j = tree.query(p)
        side = 1 if (p - xy[j]) @ right[j] >= 0 else -1
        e = edge(sta[j], side)
        return bool(e) and d < e[-1][1] + .3

    geo = {}
    for name, al in lx.alignments(C).items():
        sc = sections(C, name)
        if name.replace(" ", "_") == road.replace(" ", "_") or len(sc) < 2:
            continue
        q = lx.path(al)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        ls = np.r_[np.arange(0, d[-1], 3.0), d[-1]]
        P = np.c_[np.interp(ls, d, q[:, 0]), np.interp(ls, d, q[:, 1])]
        tg = np.gradient(P, axis=0)
        tg /= np.linalg.norm(tg, axis=1)[:, None]
        R = np.c_[tg[:, 1], -tg[:, 0]]
        lsta = np.array([r[0] for r in sc]) - float(al.get("staStart", 0))
        geo[name] = (ls, P, R, sc, lsta)
        for i in range(len(ls) - 1):
            for side in (1, -1):
                a, b = ex.edges(sc, lsta, ls[i], side), ex.edges(sc, lsta, ls[i + 1], side)
                if len(a) != len(b):
                    continue
                for (in0, out0), (in1, out1) in zip(a, b):
                    pairs = [(out0 - .15, out1 - .15)] + ([(in0 + .15, in1 + .15)] if in0 > .05 else [])
                    for o0, o1 in pairs:
                        if not on_main(P[i] + R[i] * side * o0):
                            line_quad(P, R, i, side * o0, side * o1, (245, 245, 245), z2)

    # الأرض الطبيعية: شريط 400 متر حوالين الطريق
    g, _ = surface(lx.find(lx.parse(ngl_file), "Surface")[0])
    gl = LinearNDInterpolator(g[:, :2], g[:, 2])
    lo, hi = xy.min(0) - 400, xy.max(0) + 400
    X, Y = np.meshgrid(np.arange(lo[0], hi[0], cell), np.arange(lo[1], hi[1], cell))
    mid = np.c_[X.ravel(), Y.ravel()] + cell / 2
    dist, i = tree.query(mid)
    off = ((mid - xy[i]) * right[i]).sum(1)
    reach = np.array([(section_at(d)[2][-1], section_at(d)[2][1]) for d in sta])
    limit = np.where(off >= 0, reach[i, 1], reach[i, 0]) + cell * 0.6
    keep = (dist < 400) & (dist > limit)
    if roadpts:
        keep &= cKDTree(np.vstack(roadpts)).query(mid)[0] > cell
    base = np.c_[X.ravel(), Y.ravel()][keep]
    corners = base[:, None] + np.array([(0, 0), (cell, 0), (cell, cell), (0, cell)])
    z = gl(corners)
    if cell < 18:  # مع الصورة: البحر والأماكن اللي مالهاش مناسيب تبقى مسطحة
        z = np.nan_to_num(z)
    ok = ~np.isnan(z).any(1)
    V = np.dstack([corners[ok], z[ok]])
    gt = np.vstack([V[:, [0, 1, 2]], V[:, [0, 2, 3]]])
    shade = np.tile(np.random.default_rng(1).integers(-6, 7, len(V)), 2)[:, None]

    T = np.vstack(tris + [np.array(extra), gt])
    col = np.vstack(cols + [np.array(ecol), np.array((196, 174, 128)) + shade])
    pr = np.r_[np.concatenate(bias), ebias, np.full(len(gt), 3.0)]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9
    n[n[:, 2] < 0] *= -1
    light = np.clip(n @ np.array([0.45, -0.35, 0.82]), 0, 1)
    col = col * (0.5 + 0.6 * light)[:, None]
    cx, cy = T.mean(1)[:, 0], T.mean(1)[:, 1]
    patches = np.sin(cx / 47) * np.sin(cy / 61) + 0.6 * np.sin((cx + cy) / 23)
    jitter = np.random.default_rng(2).normal(0, 1, len(T))
    g0 = len(T) - len(gt)
    col[g0:] += (patches[g0:] * 7 + jitter[g0:] * 2)[:, None]
    road_n = g0 - len(extra)
    col[:road_n] += (jitter[:road_n] * 1.6)[:, None]
    col = np.clip(col, 0, 255).astype(np.uint8)
    links = []
    for name, al in lx.alignments(A).items():
        if name.startswith(("Alignment -", "Connected", road)):
            continue
        q = lx.path(al)
        dist, i = tree.query(q[[0, -1]])
        if dist.min() > 100:
            continue
        end_i = int(np.argmin(dist))
        if end_i == 1:
            q = q[::-1]  # ابدأ من ناحية الطريق الرئيسي
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        prof = lx.profiles(al)
        if prof:
            pr_ = next(iter(prof.values()))
            own = d if end_i == 0 else d[-1] - d
            qz = np.interp(own, pr_["station"], pr_["z"])
        else:
            qz = np.full(len(d), zc[i[end_i]])
        links.append(dict(name=name, at=float(sta[i[end_i]]), d=d, xyz=np.c_[q, qz]))
    links.sort(key=lambda k: k["at"])

    return dict(toptri=np.vstack([p[f] for n in tops for p, f in [surface(surfs[n])] if len(f)]), ng=len(gt), geo=geo, rz=zl, rz2=zl2, open=opened, ztop=ztop, gl=gl, datum=datum, tree=tree, links=links, T=T, col=col, pr=pr, mid=T.mean(1), sta=sta, xy=xy, right=right, z=zc,
                sec=sec, secsta=secsta, ground=len(T) - len(gt),
                epsg=int(next((c.get("epsgCode") for c in lx.find(A, "CoordinateSystem")), None) or 32636))


def cars(m, d, t, speed, in_tunnel=False):
    """عربيات على الحارات في الاتجاهين"""
    paints = [(225, 225, 228), (170, 35, 40), (35, 75, 140), (40, 42, 46), (190, 192, 196), (215, 160, 45)]
    tris, cols = [], []
    for k in range(m.get("ncars", 16)):
        side = 1 if k % 2 else -1
        v = 17 + k % 5 * 2
        at = d - 100 + (k * 47 + side * v * t - (d - 100)) % 500
        if not 0 < at < m["sta"][-1]:
            continue
        if not in_tunnel and scene.TUNNEL[0] - 5 <= at <= scene.TUNNEL[1] + 5:
            continue  # من بره النفق مفيش عربيات تظهر فوقه
        pave = m["sec"][min(np.searchsorted(m["secsta"], at), len(m["sec"]) - 1)][1][side]
        if not pave:
            continue
        inner, outer = pave[0]
        lanes = max(int((outer - inner - 0.3) / LANE), 1)
        off = side * (inner + 0.3 + LANE * (k // 2 % lanes + 0.5))
        x, y, z, rx, ry = (np.interp(at, m["sta"], v) for v in
                           (m["xy"][:, 0], m["xy"][:, 1], m["z"], m["right"][:, 0], m["right"][:, 1]))
        right = np.array([rx, ry, 0.0])
        ahead = np.array([-ry, rx, 0.0])
        center = np.array([x, y, z - 0.02 * abs(off)]) + right * off

        def box(length, width, z0, z1, color, shift=0.0):
            v = [center + ahead * (shift + a * length / 2) + right * (b * width / 2) + (0, 0, h)
                 for h in (z0, z1) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            for face, light in (((4, 5, 6, 7), 1.15), ((0, 1, 5, 4), 0.85), ((3, 2, 6, 7), 0.85),
                                ((0, 3, 7, 4), 0.65), ((1, 2, 6, 5), 0.7)):
                a, b, c, e = (v[n] for n in face)
                tris.extend([(a, b, c), (a, c, e)])
                cols.extend([np.clip(np.array(color) * light, 0, 255)] * 2)

        box(4.6, 2.05, 0.0, 0.08, (22, 22, 25))  # ظل
        box(4.3, 1.95, 0.15, 0.65, (25, 25, 28))  # عجل
        box(4.5, 1.85, 0.45, 1.05, paints[k % 6])
        box(2.4, 1.7, 1.05, 1.55, (70, 100, 125), -0.3 * side)
        box(1.9, 1.65, 1.55, 1.65, paints[k % 6], -0.3 * side)
    return np.array(tris).reshape(-1, 3, 3), np.array(cols).reshape(-1, 3)


def render(m, d, height, lateral, t=0.0, speed=16.0, view=None, label="", W=960, H=544, ss=2.0):
    t0, t1 = scene.TUNNEL
    tun = t0 - 60 < d < t1 + 60 and height < 30 and view is None
    if tun:  # الكاميرا تدخل النفق على نص حارة الاتجاه اللي هي فيه، وبالتدريج من 60 متر قبله
        side = -1 if lateral < 0 else 1
        e = ex.edges(m["sec"], m["secsta"], float(np.clip(d, t0, t1)), side)
        lane = side * (float(np.mean(e[0])) if e else 10.0)
        k = float(np.clip(1 - max(t0 - d, d - t1, 0.0) / 60.0, 0, 1))
        k = k * k * (3 - 2 * k)
        height, lateral = height + (min(height, 4.5) - height) * k, lateral + (lane - lateral) * k
    inside = tun and t0 <= d <= t1

    def at(s, h):
        x, y, z, rx, ry = (np.interp(s, m["sta"], v) for v in
                           (m["xy"][:, 0], m["xy"][:, 1], m["z"], m["right"][:, 0], m["right"][:, 1]))
        return np.array([x + rx * lateral, y + ry * lateral, z + h])

    pos, target = view if view else (at(d, height), at(d + 60, 1.0))
    f = (target - pos) / np.linalg.norm(target - pos)
    r = np.cross(f, [0, 0, 1])
    r /= np.linalg.norm(r)
    R = np.c_[r, np.cross(r, f), f]
    near = np.where(((m["mid"][:, :2] - pos[:2]) ** 2).sum(1) < 650 ** 2)[0]
    if inside:
        near = near[~m["hide"][near]]
    car_t, car_c = cars(m, d, t, speed, inside)
    tris = np.vstack([m["T"][near], car_t])
    colors = np.vstack([m["col"][near], car_c]).astype(float)
    prio = np.r_[m["pr"][near], np.full(len(car_t), -7.0)]
    layer = np.r_[m["layer"][near], np.full(len(car_t), 2)]  # 0 الطريق والأرض، 1 اليوتيرن، 2 العربيات
    cam = (tris - pos) @ R
    NEAR = 1.0
    ok = cam[:, :, 2] > NEAR
    vis = ok.all(1)
    # المثلثات اللي بتعدي على مستوى الكاميرا بتتقص بدل ما تتشال (عشان الحيطان والسقف جنب الكاميرا ماتختفيش)
    ex_c, ex_col, ex_pr, ex_ly = [], [], [], []
    for i in np.where(ok.any(1) & ~vis)[0]:
        poly = []
        for a, b in zip(cam[i], np.roll(cam[i], -1, axis=0)):
            if a[2] > NEAR:
                poly.append(a)
            if (a[2] > NEAR) != (b[2] > NEAR):
                poly.append(a + (b - a) * (NEAR - a[2]) / (b[2] - a[2]))
        for j in range(1, len(poly) - 1):
            ex_c.append([poly[0], poly[j], poly[j + 1]])
            ex_col.append(colors[i]); ex_pr.append(prio[i]); ex_ly.append(layer[i])
    c, colors, prio, layer = cam[vis], colors[vis], prio[vis], layer[vis]
    if ex_c:
        c = np.vstack([c, np.array(ex_c)])
        colors, prio, layer = np.vstack([colors, ex_col]), np.r_[prio, ex_pr], np.r_[layer, ex_ly]
    depth = c[:, :, 2].mean(1)
    haze = np.array([205, 216, 226])
    fog = np.clip((depth - 80) / 700, 0, 0.8)[:, None]
    colors = (colors * (1 - fog) + haze * fog).astype(int)
    W2, H2 = int(W * ss), int(H * ss)
    F = W2 / 2 / np.tan(np.radians(35))
    sx = W2 / 2 + F * c[:, :, 0] / c[:, :, 2]
    sy = H2 / 2 - F * c[:, :, 1] / c[:, :, 2]
    horizon = int(np.clip(H2 / 2 + F * f[2] / np.hypot(f[0], f[1]), 1, H2 - 1))
    bg = np.empty((H2, 3))
    k = np.linspace(0, 1, horizon)[:, None]
    bg[:horizon] = np.array([92, 148, 214]) * (1 - k) + haze * k
    k = np.clip(np.linspace(0, 4, H2 - horizon), 0, 1)[:, None]
    bg[horizon:] = haze * (1 - k) + np.array([188, 168, 126]) * k
    img = Image.fromarray(np.repeat(bg[:, None].astype(np.uint8), W2, axis=1))
    draw = ImageDraw.Draw(img)
    w_, h_ = np.ptp(sx, axis=1), np.ptp(sy, axis=1)
    on = np.where((sx.max(1) >= 0) & (sx.min(1) <= W2) & (sy.max(1) >= 0) & (sy.min(1) <= H2)
                  & ((w_ > 0.8) | (h_ > 0.8)))[0]  # استبعد اللي برة الشاشة أو صغير جدا
    on = on[np.lexsort((-(depth + prio)[on], layer[on]))]  # الطبقة الأول، وجواها الأبعد يترسم الأول
    for pts, color in zip(np.dstack([sx[on], sy[on]]).reshape(-1, 6).tolist(), colors[on].tolist()):
        draw.polygon(pts, fill=tuple(color))
    scene.draw_signs(img, m, pos, R, F)
    img = img.resize((W, H), Image.BOX)
    if label:
        ImageDraw.Draw(img).text((W / 2, 30), label, anchor="mm", fill="white",
                                 font=ImageFont.load_default(26), stroke_width=2, stroke_fill="black")
    return img


def plan(m, a, b, speed, height, links, fps=24):
    """قائمة اللقطات: (محطة على الرئيسي، كاميرا حرة أو None، اسم)"""
    step = speed / fps
    shots, here = [], a
    for ln in links:
        shots += [(d, None, "") for d in np.arange(here, ln["at"], step)]
        here = ln["at"]
        shots += [(here, None, ln["name"])] * (2 * fps)  # وقفة

        def point(s, h):
            return np.array([np.interp(s, ln["d"], ln["xyz"][:, k]) for k in range(3)]) + (0, 0, h)

        far = min(ln["d"][-1], 400.0)
        go = np.arange(0, far, step)
        for s in go:  # دخول
            shots.append((here, (point(s, height), point(min(s + 40, far + 1), 1.0)), ln["name"]))
        shots += [shots[-1]] * fps
        for s in go[::-1]:  # رجوع
            shots.append((here, (point(s, height), point(max(s - 40, -1), 1.0)), ln["name"] + " - back"))
    shots += [(d, None, "") for d in np.arange(here, b, step)]
    return shots


st.set_page_config(page_title="موديل الطريق", layout="wide")
st.title("موديل الطريق من LandXML")
with st.sidebar:
    files = [st.file_uploader(t, type="xml") for t in ("الأرض الطبيعية NGL", "الأليمنت", "الكوريدور")]
if not all(files):
    st.info("ارفع ملفات LandXML التلاتة من الشريط الجانبي.")
    st.stop()

@st.cache_data
def road_names(f):
    al = lx.alignments(lx.parse(f))
    return sorted(al, key=lambda n: -float(al[n].get("length", 0)))


@st.cache_data
def top_names(f):
    return ["".join(c for c in x.get("name", "").lower() if c.isalnum())
            for x in lx.find(lx.parse(f), "Surface") if "TOP" in x.get("name", "").upper()]


norm = lambda n: "".join(c for c in n.lower() if c.isalnum())
names = sorted(road_names(files[1]), key=lambda n: not any(t.startswith(norm(n)) for t in top_names(files[2])))
road = st.sidebar.selectbox("الطريق الرئيسي", names)
uturns = st.sidebar.text_input("محطات اليوتيرن (مثال 2380-2425, 4780-4825) - فاضي = تلقائي")
try:
    sat = st.sidebar.file_uploader("صورة القمر الصناعي", type=["jpg", "png"])
    jgw = st.sidebar.file_uploader("ملف الإحداثيات JGW", type=["jgw", "pgw"])
    m = scene.add(build(*files, road, 14.0 if sat and jgw else 18.0, uturns), sat, jgw)
except ValueError as err:
    st.error(str(err))
    st.stop()
st.caption("اليوتيرنات: " + "، ".join(f"{x:.0f}-{y:.0f}" for x, y in m["open"]))
end = float(m["sta"][-1])
a, b = st.slider("المحطات (متر)", 0.0, end, (0.0, min(1200.0, end)), 50.0)
kmh = st.slider("سرعة الكاميرا (كم/ساعة) - أقل = فيديو أطول", 15, 120, 50, 5)
speed = kmh / 3.6
seconds = min((b - a) / speed, 180.0)
st.caption(f"مدة الفيديو: {seconds:.0f} ثانية (بحد أقصى 180)")
b = a + speed * seconds
options = {f'{ln["name"]}  ({ln["at"] / 1000:.2f} كم)': ln for ln in m["links"]}
chosen = st.multiselect("الوصلات اللي الكاميرا تدخلها", list(options), default=list(options))
links = [options[k] for k in options if k in chosen and a <= options[k]["at"] <= b]
st.caption(f"وصلات داخل المسافة المختارة: {len(links)}")
view_mode = st.radio("المنظور", ["عادي", "السواق", "درون"], horizontal=True)
height = st.slider("ارتفاع الكاميرا (م)", 1.2, 150.0, {"عادي": 6.0, "السواق": 1.4, "درون": 80.0}[view_mode])
lateral = st.slider("إزاحة الكاميرا عن المحور (م، موجب = يمين)", -40.0, 40.0, 9.0)
m["ncars"] = st.sidebar.slider("عدد العربيات", 0, 40, 6)
st.sidebar.caption("الكتابة على الفيديو بالإنجليزي")
labels = [("Project", ""), ("Owner", ""), ("Consultant", ""), ("Contractor", "")]
texts = [(k, st.sidebar.text_input(k, v)) for k, v in labels]
logo = st.sidebar.file_uploader("اللوجو", type=["png", "jpg"])
info = dict(lines=[f"{k}: {v}" for k, v in texts if v], sunset=st.sidebar.checkbox("وقت الغروب"),
            logo=Image.open(logo).convert("RGBA") if logo else None)
st.image(ex.overlay(render(m, a, height, lateral, 0.0, speed), m, a, info), use_container_width=True)

QUALITY = {"سريع (للتجربة)": (640, 368, 12, 1.0), "متوسط": (960, 544, 18, 1.5), "عالي": (1280, 720, 24, 2.0)}
W, H, fps, ss = QUALITY[st.radio("جودة الفيديو", list(QUALITY), horizontal=True)]
if st.button("اعمل الفيديو"):
    path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    bar = st.progress(0.0, "بيتم تصوير الفيديو")
    shots = plan(m, a, b, speed, height, links, fps)
    with imageio.get_writer(path, fps=fps, codec="libx264") as out:
        for k, (d, view, label) in enumerate(shots):
            out.append_data(np.asarray(ex.overlay(render(m, d, height, lateral, k / fps, speed, view, label, W, H, ss), m, d, info)))
            bar.progress((k + 1) / len(shots), "بيتم تصوير الفيديو")
    bar.empty()
    with open(path, "rb") as fh:
        st.session_state.video = fh.read()
if "video" in st.session_state:
    st.video(st.session_state.video)
    st.download_button("نزّل الفيديو MP4", st.session_state.video, "road.mp4", "video/mp4")

st.header("الحصر والتوقيع والشيتات")
qa, qb = st.slider("من محطة إلى محطة", 0.0, end, (0.0, end), 20.0, key="q")
step = st.selectbox("المسافة بين المحطات", [20, 10, 5])
depth = st.number_input("عمق طبقة التشغيل تحت المنسوب النهائي (م)", 0.0, 5.0, 0.0, 0.01)
thick = {n: st.number_input(f"سمك {n} (م)", 0.0, 2.0, 0.0, 0.01) for n in ("Pave1", "Pave2", "Base", "SubBase")}
if st.button("طلّع ملف Excel"):
    st.session_state.xlsx = ex.excel(m, qa, qb, step, depth, thick)
if "xlsx" in st.session_state:
    st.download_button("نزّل الشيتات", st.session_state.xlsx, "road_sheets.xlsx")

stake.ui(m)
