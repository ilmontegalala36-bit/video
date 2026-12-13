import tempfile
import imageio.v2 as imageio
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import cKDTree
import landxml as lx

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
        if a.get("name") != key:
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
def build(ngl_file, align_file, cor_file, road):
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

    tris, cols, bias, roadpts, top_pts = [], [], [], [], []
    main_key = road.replace(" ", "_").lower()
    for name in use:
        p, f = surface(surfs[name])
        if not len(f):
            continue
        t = p[f]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        flat = np.abs(n[:, 2]) / (np.linalg.norm(n, axis=1) + 1e-9) > 0.99
        color = np.where(flat[:, None], (62, 64, 70), (176, 148, 104))
        if name.lower().startswith(main_key):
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
    for i in range(len(sta) - 1):
        def bar(j, o, h):
            return np.r_[xy[j] + right[j] * o, zc[j] + h]
        for (o1, h1), (o2, h2) in zip(NJ[:-1], NJ[1:]):
            quad(bar(i, o1, h1), bar(i + 1, o1, h1), bar(i + 1, o2, h2), bar(i, o2, h2), (205, 205, 198), -4)

    # علامات الحارات من حدود الأسفلت في القطاعات
    for side in (1, -1):
        for i in range(len(sta) - 1):
            pave = section_at(sta[i])[1][side]
            if not pave:
                continue
            inner, outer = pave[0]
            lanes = [(inner + 0.3, (245, 195, 40), False), (outer - 0.15, (245, 245, 245), False)]
            lanes += [(o, (245, 245, 245), True) for o in np.arange(inner + 0.3 + LANE, outer - 2, LANE)]
            for off, color, dashed in lanes:
                if dashed and i % 4 > 0:
                    continue
                q = np.array([xy[j] + right[j] * side * (off + w) for j, w in
                              ((i, -.09), (i + 1, -.09), (i + 1, .09), (i, .09))])
                quad(*np.c_[q, ztop(q) + 0.04], color, -6)

    # الأرض الطبيعية: شريط 400 متر حوالين الطريق
    g, _ = surface(lx.find(lx.parse(ngl_file), "Surface")[0])
    gl = LinearNDInterpolator(g[:, :2], g[:, 2])
    cell = 14.0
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
    col = np.clip(col * (0.5 + 0.6 * light)[:, None], 0, 255).astype(np.uint8)
    return dict(T=T, col=col, pr=pr, mid=T.mean(1), sta=sta, xy=xy, right=right, z=zc,
                sec=sec)


def render(m, d, height, lateral, W=960, H=544):
    def at(s, h):
        x, y, z, rx, ry = (np.interp(s, m["sta"], v) for v in
                           (m["xy"][:, 0], m["xy"][:, 1], m["z"], m["right"][:, 0], m["right"][:, 1]))
        return np.array([x + rx * lateral, y + ry * lateral, z + h])

    pos, target = at(d, height), at(d + 60, 1.0)
    f = (target - pos) / np.linalg.norm(target - pos)
    r = np.cross(f, [0, 0, 1])
    r /= np.linalg.norm(r)
    R = np.c_[r, np.cross(r, f), f]
    near = np.where(((m["mid"][:, :2] - pos[:2]) ** 2).sum(1) < 700 ** 2)[0]
    cam = (m["T"][near] - pos) @ R
    vis = (cam[:, :, 2] > 1).all(1)
    idx, c = near[vis], cam[vis]
    W2, H2 = W * 2, H * 2
    F = W2 / 2 / np.tan(np.radians(35))
    sx = W2 / 2 + F * c[:, :, 0] / c[:, :, 2]
    sy = H2 / 2 - F * c[:, :, 1] / c[:, :, 2]
    img = Image.new("RGB", (W2, H2), (160, 200, 236))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, H2 / 2 + F * f[2] / np.hypot(f[0], f[1]), W2, H2], fill=(188, 168, 126))
    for j in np.argsort(-(c[:, :, 2].mean(1) + m["pr"][idx])):
        draw.polygon(list(zip(sx[j], sy[j])), fill=tuple(int(v) for v in m["col"][idx[j]]))
    return img.resize((W, H), Image.LANCZOS)


st.set_page_config(page_title="موديل الطريق", layout="wide")
st.title("موديل الطريق من LandXML")
with st.sidebar:
    files = [st.file_uploader(t, type="xml") for t in ("الأرض الطبيعية NGL", "الأليمنت", "الكوريدور")]
if not all(files):
    st.info("ارفع ملفات LandXML التلاتة من الشريط الجانبي.")
    st.stop()

m = build(*files, "Main Road")
end = float(m["sta"][-1])
a, b = st.slider("المحطات (متر)", 0.0, end, (0.0, min(1200.0, end)), 50.0)
seconds = st.slider("مدة الفيديو (ثانية)", 5, 60, 20)
height = st.slider("ارتفاع الكاميرا (م)", 2.0, 60.0, 9.0)
lateral = st.slider("إزاحة الكاميرا عن المحور (م، موجب = يمين)", -40.0, 40.0, 9.0)
st.image(render(m, a, height, lateral), use_container_width=True)

if st.button("اعمل الفيديو"):
    path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    bar = st.progress(0.0, "بيتم تصوير الفيديو")
    frames = seconds * 24
    with imageio.get_writer(path, fps=24, codec="libx264") as out:
        for k, d in enumerate(np.linspace(a, b, frames)):
            out.append_data(np.asarray(render(m, d, height, lateral)))
            bar.progress((k + 1) / frames, "بيتم تصوير الفيديو")
    bar.empty()
    with open(path, "rb") as fh:
        st.session_state.video = fh.read()
if "video" in st.session_state:
    st.video(st.session_state.video)
    st.download_button("نزّل الفيديو MP4", st.session_state.video, "road.mp4", "video/mp4")
