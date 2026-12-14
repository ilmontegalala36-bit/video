"""صورة القمر الصناعي، النفق، فيونكة اليوتيرن (للعرض فقط)، واللوحات"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from extra import edges

UTURN = "U-TURN"
TUNNEL, CLEAR = (7450.0, 7500.0), 6.5  # بداية ونهاية النفق (محطة)، والارتفاع الحر
CONC, ASPH, DIRT, CURB, SAND = (172, 170, 164), (62, 64, 70), (170, 140, 100), (240, 240, 235), (196, 174, 128)


def add(m, image=None, jgw=None):
    m = dict(m)
    T, C, P, H, L, K = [], [], [], [], [], []

    def quad(a, b, c, d, color, pr=0.0, hide=False, layer=0, keep=False):
        T.extend([(a, b, c), (a, c, d)])
        C.extend([color] * 2)
        P.extend([pr] * 2)
        H.extend([hide] * 2)
        L.extend([layer] * 2)
        K.extend([keep] * 2)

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
        # طريق أسفلت عمودي على النفق بيعدي من فوقه
        cd = (t0 + t1) / 2
        w_c, z_c, offs_c, top_c = S[len(S) // 2]
        hw, zs = offs_c[-1], np.array([p[2] for p in top_c])
        xs = np.linspace(-hw - 40, hw + 40, 61)

        def road_z(o):
            if abs(o) <= hw:
                return float(np.interp(o, offs_c, zs)) + .15
            g = float(m["gl"](pt(cd, o, 0)[None, :2])[0])
            edge_z = zs[-1] if o > 0 else zs[0]
            g = g if g == g else edge_z
            t = min((abs(o) - hw) / 25.0, 1.0)  # نزول تدريجي من فوق النفق للأرض الطبيعية
            return edge_z * (1 - t) + g * t + .15

        RW = (t1 - t0) / 2  # الطريق بعرض النفق (طوله على المحور)، اتجاهين وبينهم نيوجرسي
        WH = (245, 245, 245)
        NJP = [(-.305, 0), (-.305, .075), (-.18, .33), (-.075, .81), (.075, .81), (.18, .33), (.305, .075), (.305, 0)]
        for o0, o1 in zip(xs[:-1], xs[1:]):
            z0, z1 = road_z(o0), road_z(o1)
            quad(pt(cd - RW, o0, z0), pt(cd + RW, o0, z0), pt(cd + RW, o1, z1), pt(cd - RW, o1, z1), ASPH, -1.5, True, keep=True)
            for sd in (-1, 1):  # خطوط الحدود الخارجية
                quad(pt(cd + sd * (RW - .45), o0, z0 + .03), pt(cd + sd * (RW - .15), o0, z0 + .03),
                     pt(cd + sd * (RW - .15), o1, z1 + .03), pt(cd + sd * (RW - .45), o1, z1 + .03), WH, -2.5, True, keep=True)
                for off in np.arange(.31 + 3.65, RW - 1.5, 3.65):  # فواصل الحارات
                    if int(o0 // 2.4) % 2 == 0:
                        o1d = min(o1, o0 + 2.4)
                        zz1 = road_z(o1d)
                        quad(pt(cd + sd * (off - .1), o0, z0 + .03), pt(cd + sd * (off + .1), o0, z0 + .03),
                             pt(cd + sd * (off + .1), o1d, zz1 + .03), pt(cd + sd * (off - .1), o1d, zz1 + .03), WH, -2.5, True, keep=True)
            for (x1, h1), (x2, h2) in zip(NJP[:-1], NJP[1:]):  # النيوجرسي في النص
                quad(pt(cd + x1, o0, z0 + h1), pt(cd + x1, o1, z1 + h1), pt(cd + x2, o1, z1 + h2), pt(cd + x2, o0, z0 + h2),
                     (205, 205, 198), -3.0, True, keep=True)
        for d, (w, z, offs, top) in ((t0, S[0]), (t1, S[-1])):  # الواجهتين
            for j in range(len(top) - 1):
                u, v = offs[j], offs[j + 1]
                low = z + CLEAR if max(abs(u), abs(v)) <= w + .1 else z
                quad(pt(d, u, low), pt(d, v, low), top[j + 1], top[j], CONC, -1)

    # ---------- اليوتيرن: فتحة عادية في الجزيرة الوسطية (شكل للعرض فقط) ----------
    # بتترسم في طبقة 1: فوق سطح التصميم الأصلي وتحت العربيات
    def inner_edge(d, side):
        e = edges(m["sec"], m["secsta"], d, side)
        return float(e[0][0]) if e else 0.0

    WHITE = (245, 245, 245)
    for lo, hi in m["open"]:
        wl, wr = (max(inner_edge(lo - 8, s), .65) for s in (-1, 1))  # عرض الجزيرة يمين وشمال
        R = min(6.0, wl + wr)  # نصف قطر تدوير ركن الجزيرة

        def fillet(s):  # العمق اللي الأسفلت بيدخله في ركن الجزيرة قبل الفتحة وبعدها
            k = np.clip(s, 0, R)
            return R - np.sqrt(max(R * R - k * k, 0.0))

        ss = np.r_[np.linspace(lo - R, lo, 9)[:-1], np.arange(lo, hi, 2.0), np.linspace(hi, hi + R, 9)]
        for a, b in zip(ss[:-1], ss[1:]):
            mid = (a + b) / 2
            if mid < lo:
                depth = lambda s: R - np.sqrt(max(R * R - (R - (lo - s)) ** 2, 0.0)) if lo - R <= s else 0.0
            elif mid > hi:
                depth = lambda s: R - np.sqrt(max(R * R - (R - (s - hi)) ** 2, 0.0)) if s <= hi + R else 0.0
            else:
                depth = lambda s: R
            da, db = depth(a), depth(b)
            # الأسفلت من حافة الأسفلت الأصلية ناحية الجزيرة بعمق الفتحة (كامل جوه الفتحة)
            full = min(da, db) >= R - 1e-6
            for side, w in ((1, wr), (-1, wl)):
                o_in = side * (w - min(max(da, db), w) if not full else 0.0)
                oa = side * (w - da) if not full else 0.0
                ob = side * (w - db) if not full else 0.0
                quad(pt(a, side * (w + .3)), pt(b, side * (w + .3)), pt(b, ob), pt(a, oa), ASPH, -7, layer=1)
        # خط فاصل متقطع على حدود الفتحة (حافة الحارة الداخلية)
        for side, w in ((1, wr), (-1, wl)):
            for a in np.arange(lo, hi - 1.5, 6.0):
                quad(pt(a, side * (w + .15)), pt(a + 3, side * (w + .15)), pt(a + 3, side * (w - .05)), pt(a, side * (w - .05)), WHITE, -7.3, layer=1)

    # ---------- اللوحات: أول الطريق وكل 1 كم ----------
    m["signs"] = []
    for d in [30.0, *np.arange(1000.0, m["sta"][-1], 1000.0)]:
        for s, name in ((1, "الزعفرانة"), (-1, "القاهرة")):
            e = edges(m["sec"], m["secsta"], d, s)
            if e:
                m["signs"].append((pt(d, s * (e[-1][1] + 4)), name))

    # لوحة يوتيرن قبل كل فتحة بـ 100 متر، لكل اتجاه على ناحيته
    for lo, hi in m["open"]:
        for s, d in ((1, lo - 100), (-1, hi + 100)):
            near_tunnel = TUNNEL[0] - 200 <= d <= TUNNEL[1] + 200  # مفيش لوحة يوتيرن قرب النفق
            e = edges(m["sec"], m["secsta"], d, s) if 0 < d < m["sta"][-1] and not near_tunnel else None
            if e:
                m["signs"].append((pt(d, s * (e[-1][1] + 4)), UTURN))

    ng = m["ng"]
    base_T, col = m["T"], m["col"].copy()
    if paint:
        col[-ng:] = paint(base_T[-ng:].mean(1)[:, :2])
    new_T = np.array(T, float)
    new_C = np.array(C, float)
    hide = np.array(H)
    keep = np.array(K, bool)
    if paint and (hide & ~keep).any():
        new_C[hide & ~keep] = paint(new_T[hide & ~keep].mean(1)[:, :2])
    m["T"] = np.vstack([base_T, new_T])
    m["mid"] = m["T"].mean(1)
    m["col"] = np.vstack([col, new_C])
    m["pr"] = np.r_[m["pr"], P]
    m["hide"] = np.r_[np.arange(len(base_T)) >= len(base_T) - ng, hide]
    m["layer"] = np.r_[np.zeros(len(base_T), int), L]
    return m


def sign_image(name):
    im = Image.new("RGB", (600, 280), (10, 80, 170))
    g = ImageDraw.Draw(im)
    g.rectangle((8, 8, 591, 271), outline="white", width=10)
    if name == UTURN:  # سهم لفة للخلف + الكلمة بالعربي والإنجليزي
        g.line([(130, 230), (130, 110)], fill="white", width=26)
        g.arc((130, 60, 270, 160), 180, 360, fill="white", width=26)
        g.line([(270, 110), (270, 200)], fill="white", width=26)
        g.polygon([(225, 190), (315, 190), (270, 245)], fill="white")
        font = ImageFont.truetype("sign.ttf", 90)
        g.text((440, 95), "يوتيرن", font=font, anchor="mm", fill="white")
        g.text((440, 195), "U-TURN", font=ImageFont.truetype("sign.ttf", 64), anchor="mm", fill="white")
        return im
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
