"""صورة القمر الصناعي، النفق، فيونكة اليوتيرن (للعرض فقط)، واللوحات"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from extra import edges

TUNNEL, CLEAR = (7350.0, 7550.0), 6.5
CONC, ASPH, DIRT, CURB, SAND = (172, 170, 164), (62, 64, 70), (170, 140, 100), (240, 240, 235), (196, 174, 128)


def add(m, image=None, jgw=None):
    m = dict(m)
    T, C, P, H = [], [], [], []

    def quad(a, b, c, d, color, pr=0.0, hide=False):
        T.extend([(a, b, c), (a, c, d)])
        C.extend([color] * 2)
        P.extend([pr] * 2)
        H.extend([hide] * 2)

    def pt(d, o, z=None):
        x, y, rx, ry = (np.interp(d, m["sta"], v) for v in (m["xy"][:, 0], m["xy"][:, 1], m["right"][:, 0], m["right"][:, 1]))
        p = np.array([x + rx * o, y + ry * o])
        return np.r_[p, float(m["ztop"](p[None])[0]) + .1 if z is None else z]

    paint = None
    if image and jgw:
        a, d, b, e, c, f = map(float, jgw.getvalue().split())
        px = np.asarray(Image.open(image).convert("RGB"))
        inv, org = np.linalg.inv([[a, b], [d, e]]), np.array([c, f])

        def paint(p):
            q = np.rint((p - org) @ inv.T).astype(int)
            return px[q[:, 1].clip(0, px.shape[0] - 1), q[:, 0].clip(0, px.shape[1] - 1)].astype(float)

    # ---------- النفق: فتحتين وصف أعمدة في النص، والأرض الطبيعية فوقه ----------
    t0, t1 = TUNNEL
    if m["sta"][-1] >= t1:
        def section(d):
            j = min(np.searchsorted(m["secsta"], d), len(m["sec"]) - 1)
            _, _, ext = m["sec"][j]
            w = max(edges(m["sec"], m["secsta"], d, s)[-1][1] for s in (-1, 1)) + 1
            z = float(m["ztop"](pt(d, 0, 0)[None, :2])[0])
            offs = np.r_[-max(ext[-1], w) - 8, -w, np.linspace(-w, w, 7)[1:-1], w, max(ext[1], w) + 8]
            top = []
            for o in offs:
                g = float(m["gl"](pt(d, o, 0)[None, :2])[0])
                top.append(pt(d, o, max(g if g == g else 0, z + CLEAR + 1)))
            return w, z, offs, top

        ds = np.arange(t0, t1 + 1, 4.0)
        S = [section(d) for d in ds]
        for k in range(len(ds) - 1):
            a, b = ds[k], ds[k + 1]
            (w0, z0, o0, g0), (w1, z1, o1, g1) = S[k], S[k + 1]
            for j in range(len(g0) - 1):
                quad(g0[j], g1[j], g1[j + 1], g0[j + 1], SAND, 3.0, True)
            for s in (-1, 1):
                quad(pt(a, s * w0, z0), pt(b, s * w1, z1), pt(b, s * w1, z1 + CLEAR), pt(a, s * w0, z0 + CLEAR), CONC)
            for u, v in zip(np.linspace(-1, 1, 7)[:-1], np.linspace(-1, 1, 7)[1:]):
                quad(pt(a, u * w0, z0 + CLEAR), pt(b, u * w1, z1 + CLEAR), pt(b, v * w1, z1 + CLEAR), pt(a, v * w0, z0 + CLEAR), (120, 120, 118))
            if k % 2 == 0:
                for o in (-.4, .4):
                    quad(pt(a, o, z0), pt(a + .8, o, z0), pt(a + .8, o, z0 + CLEAR), pt(a, o, z0 + CLEAR), CONC, -1)
                quad(pt(a, -.4, z0), pt(a, .4, z0), pt(a, .4, z0 + CLEAR), pt(a, -.4, z0 + CLEAR), (200, 198, 190), -1.2)
            if k % 3 == 0:
                for o in (-21, 21):
                    h = z0 + CLEAR - .1
                    quad(pt(a, o - .5, h), pt(a + 2, o - .5, h), pt(a + 2, o + .5, h), pt(a, o + .5, h), (255, 245, 190), -2)
        for d, (w, z, offs, top) in ((t0, S[0]), (t1, S[-1])):  # الواجهتين
            for j in range(len(top) - 1):
                u, v = offs[j], offs[j + 1]
                low = z + CLEAR if max(abs(u), abs(v)) <= w + .1 else z
                quad(pt(d, u, low), pt(d, v, low), top[j + 1], top[j], CONC, -1)

    # ---------- فيونكة اليوتيرن (شكل للعرض فقط) ----------
    for lo, hi in m["open"]:
        c = (lo + hi) / 2
        cuts = np.linspace(c - 48, c + 48, 17)
        for a, b in zip(cuts[:-1], cuts[1:]):
            for u, v in ((-11.6, -4), (-4, 4), (4, 11.6)):
                quad(pt(a, u), pt(b, u), pt(b, v), pt(a, v), DIRT, -6.5)
        t = np.linspace(0, 1, 36)[:, None]
        ctrl = np.array([(-40, 12), (8, 14), (8, -14), (-40, -12)])
        path = (1 - t) ** 3 * ctrl[0] + 3 * (1 - t) ** 2 * t * ctrl[1] + 3 * (1 - t) * t ** 2 * ctrl[2] + t ** 3 * ctrl[3]
        for sign in (1, -1):
            q = path * sign + (c, 0)
            n = np.gradient(q, axis=0)
            n = np.c_[-n[:, 1], n[:, 0]] / np.linalg.norm(n, axis=1)[:, None]
            for i in range(len(q) - 1):
                for u, v, color, pr in ((-3.5, 3.5, ASPH, -7), (-3.7, -3.4, CURB, -7.3), (3.4, 3.7, CURB, -7.3)):
                    quad(pt(*(q[i] + n[i] * u)), pt(*(q[i + 1] + n[i + 1] * u)),
                         pt(*(q[i + 1] + n[i + 1] * v)), pt(*(q[i] + n[i] * v)), color, pr)

    # ---------- اللوحات: أول الطريق وكل 1 كم ----------
    m["signs"] = []
    for d in [30.0, *np.arange(1000.0, m["sta"][-1], 1000.0)]:
        for s, name in ((1, "الزعفرانة"), (-1, "القاهرة")):
            e = edges(m["sec"], m["secsta"], d, s)
            if e:
                m["signs"].append((pt(d, s * (e[-1][1] + 4)), name))

    ng = m["ng"]
    base_T, col = m["T"], m["col"].copy()
    if paint:
        col[-ng:] = paint(base_T[-ng:].mean(1)[:, :2])
    new_T = np.array(T, float)
    new_C = np.array(C, float)
    hide = np.array(H)
    if paint and hide.any():
        new_C[hide] = paint(new_T[hide].mean(1)[:, :2])
    m["T"] = np.vstack([base_T, new_T])
    m["mid"] = m["T"].mean(1)
    m["col"] = np.vstack([col, new_C])
    m["pr"] = np.r_[m["pr"], P]
    m["hide"] = np.r_[np.arange(len(base_T)) >= len(base_T) - ng, hide]
    return m


def sign_image(name):
    im = Image.new("RGB", (600, 280), (10, 80, 170))
    g = ImageDraw.Draw(im)
    g.rectangle((8, 8, 591, 271), outline="white", width=10)
    for y, s, size in ((80, "اتجاه", 80), (190, name, 120)):
        g.text((300, y), s, font=ImageFont.truetype("sign.ttf", size), anchor="mm", fill="white")
    return im


def draw_signs(img, m, pos, R, F):
    """لوحة 12×5.6 م بتكبر كل ما تقرب"""
    W, H = img.size
    g = ImageDraw.Draw(img)
    for p, name in sorted(m["signs"], key=lambda s: -np.linalg.norm(s[0] - pos)):
        x, y, z = (p + (0, 0, 7) - pos) @ R
        if not 12 < z < 350:
            continue
        w, h = int(F * 12 / z), int(F * 5.6 / z)
        cx, cy = W / 2 + F * x / z, H / 2 - F * y / z
        if w < 8 or not -w < cx < W + w:
            continue
        g.line((cx, cy, cx, cy + F * 7 / z), fill=(90, 90, 90), width=max(w // 30, 1))
        img.paste(sign_image(name).resize((w, h)), (int(cx - w / 2), int(cy - h / 2)))
