import math
import sys
import time
from pathlib import Path

import numpy as np
import pygame

TAU = np.pi * 2
GOLDEN = np.pi * (3.0 - np.sqrt(5.0))
LOOP = 21.2

# Timeline (seconds)
T_BUILD = (0.15, 2.15)
T_TRIM = 2.05
T_TURN = (2.40, 4.40)
T_CLASP_FLASH = 4.25
T_OPEN = (4.50, 6.85)
T_RISE = (6.00, 9.10)
T_MACRO_IN = (9.20, 13.60)
T_MACRO_OUT = (17.60, 20.10)
FLASH = 0.50

# Material IDs
VELVET, LINING, CUSHION, GOLD_M, CLASP, PAVE, DIAMOND, TABLE = range(8)

C = lambda ch: ord(ch) - 32
SLOPE = np.array([C(c) for c in "-/|\\-"], dtype=np.int32)

# Material-specific static ASCII shading pools (4 brightness levels x 12 variants)
POOLS = [
    [".,:-", ":-=+", "=+*#", "*#%@"],       # 0: plush velvet / cushion / tabletop
    [":=+*", "=+*#", "+#%@", "#&@%"],       # 1: polished 18K gold / clasp
    [".;/\\", "+<>*", "xX#%", "*%#@"],      # 2: faceted crystal diamond / pave
]
FILL = np.array(
    [[[C(p[lv][j % len(p[lv])]) for j in range(12)] for lv in range(4)] for p in POOLS],
    dtype=np.int32,
)
POOL_FOR = np.array([0, 0, 0, 1, 1, 2, 2, 0], dtype=np.int32)
OUTLINED = np.array([1, 1, 0, 1, 1, 0, 1, 0], dtype=bool)
HARD = np.array([1, 1, 0, 1, 1, 0, 1, 0], dtype=bool)

# Luxury studio palette
WHITE = np.array([1.00, 0.99, 0.98], np.float32)
VELVET_OUT = np.array([0.66, 0.08, 0.19], np.float32)
VELVET_RIM = np.array([0.98, 0.30, 0.45], np.float32)
VELVET_IN = np.array([0.32, 0.04, 0.12], np.float32)
CUSHION_COL = np.array([0.46, 0.06, 0.16], np.float32)
GOLD_COL = np.array([1.00, 0.80, 0.34], np.float32)
DIAMOND_BASE = np.array([0.84, 0.94, 1.00], np.float32)
BEAM_COL = np.array([1.00, 0.85, 0.46], np.float32)
PRISM_COLS = np.array(
    [
        [1.00, 0.99, 0.98],  # pure white
        [0.45, 0.94, 1.00],  # icy cyan
        [1.00, 0.56, 0.88],  # prism rose
        [1.00, 0.88, 0.42],  # warm gold
        [0.72, 0.68, 1.00],  # violet fire
    ],
    np.float32,
)

# Heart box dimensions
HEART_SCALE = 0.0365
HEART_Y_SHIFT = 2.60
Y_BOT, Y_SPLIT, Y_TOP = -0.50, -0.08, 0.19
BEVEL_R = 0.055
RING_LOCAL_Z = 0.03


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def span(t, between):
    return float(smooth((t - between[0]) / max(between[1] - between[0], 1e-6)))


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], np.float32)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], np.float32)


def fib_sphere(n):
    i = np.arange(n, dtype=np.float32) + 0.5
    y = 1.0 - 2.0 * i / n
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    return np.stack([r * np.cos(GOLDEN * i), y, r * np.sin(GOLDEN * i)], 1).astype(np.float32)


def outline_letter(gx, gy):
    ax, ay = np.abs(gx), np.abs(gy)
    c = np.where(
        ax > 2 * ay,
        C("|"),
        np.where(
            ay > 2 * ax,
            np.where(gy > 0, C("_"), C("-")),
            np.where(gx * gy > 0, C("/"), C("\\")),
        ),
    )
    return np.where(ax + ay == 0, C("+"), c)


# Plump jewelry-box heart curve in XZ: twin lobes at -Z, pointed tip at +Z
def heart_raw(u):
    x = 16.0 * (np.sin(u) ** 3)
    yh = 13.0 * np.cos(u) - 4.6 * np.cos(2.0 * u) - 1.8 * np.cos(3.0 * u) - 0.8 * np.cos(4.0 * u)
    z = -(yh + HEART_Y_SHIFT)
    return (x * HEART_SCALE).astype(np.float32), (z * HEART_SCALE).astype(np.float32)


def sample_heart_perimeter(n_pts):
    # Arc-length uniform resampling so point density stays even around lobes, cleft, and tip
    u_dense = np.linspace(0.0, TAU, 2400, endpoint=False, dtype=np.float32)
    xd, zd = heart_raw(u_dense)
    xd_w = np.append(xd, xd[0])
    zd_w = np.append(zd, zd[0])
    seg = np.hypot(np.diff(xd_w), np.diff(zd_w))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s_uni = np.linspace(0.0, cum[-1], n_pts, endpoint=False, dtype=np.float32)
    hx = np.interp(s_uni, cum, xd_w).astype(np.float32)
    hz = np.interp(s_uni, cum, zd_w).astype(np.float32)

    tx = np.roll(hx, -1) - np.roll(hx, 1)
    tz = np.roll(hz, -1) - np.roll(hz, 1)
    tlen = np.maximum(np.hypot(tx, tz), 1e-8)
    nx, nz = tz / tlen, -tx / tlen
    if float(np.mean(hx * nx + hz * nz)) < 0.0:
        nx, nz = -nx, -nz
    return hx, hz, nx.astype(np.float32), nz.astype(np.float32)


def sample_heart_fill(r_min, r_max, dr=0.028, perim_base=180):
    # Concentric heart rings with uniform areal density
    n_rings = max(2, int(round((r_max - r_min) / dr)))
    rs = np.linspace(r_min, r_max, n_rings, dtype=np.float32)
    xs, zs, rf = [], [], []
    for r in rs:
        if r < 0.02:
            xs.append(np.array([0.0], np.float32))
            zs.append(np.array([0.0], np.float32))
            rf.append(np.array([0.0], np.float32))
            continue
        n = max(14, int(round(perim_base * r)))
        px, pz, _, _ = sample_heart_perimeter(n)
        xs.append(px * r)
        zs.append(pz * r)
        rf.append(np.full(n, r, np.float32))
    return np.concatenate(xs), np.concatenate(zs), np.concatenate(rf)


# Exact rear lobe hinge line & front tip clasp coordinates
_PX_REF, _PZ_REF, _, _ = sample_heart_perimeter(360)
Z_BACK = float(_PZ_REF.min())
Z_TIP = float(_PZ_REF.max())
LOBE_X = float(np.abs(_PX_REF[np.argmin(_PZ_REF)]))
HINGE = np.array([0.0, Y_SPLIT, Z_BACK - 0.008], np.float32)


def make_beveled_heart_shell(y0, y1, bevel_r, bevel_bot=False, bevel_top=False, n_perim=190, dy_step=0.017):
    hx, hz, nx, nz = sample_heart_perimeter(n_perim)
    pts_list, nrm_list = [], []

    y_wall_0 = y0 + (bevel_r if bevel_bot else 0.0)
    y_wall_1 = y1 - (bevel_r if bevel_top else 0.0)

    # Bottom bevel (quarter-round tuck toward bottom edge)
    if bevel_bot:
        for ang in np.linspace(-math.pi * 0.48, 0.0, 7, endpoint=False, dtype=np.float32):
            ca, sa = math.cos(ang), math.sin(ang)
            sc = 1.0 - 0.13 * (1.0 - ca)
            yv = y_wall_0 + bevel_r * sa
            pts_list.append(np.stack([hx * sc, np.full(n_perim, yv, np.float32), hz * sc], 1))
            nrm_list.append(unit(np.stack([nx * ca, np.full(n_perim, sa, np.float32), nz * ca], 1)))

    # Vertical heart side wall
    n_wall = max(4, int(round((y_wall_1 - y_wall_0) / dy_step)))
    for yv in np.linspace(y_wall_0, y_wall_1, n_wall, dtype=np.float32):
        pts_list.append(np.stack([hx, np.full(n_perim, yv, np.float32), hz], 1))
        nrm_list.append(np.stack([nx, np.zeros(n_perim, np.float32), nz], 1))

    # Top bevel (smooth rounded lid edge)
    if bevel_top:
        for ang in np.linspace(0.0, math.pi * 0.48, 8, dtype=np.float32)[1:]:
            ca, sa = math.cos(ang), math.sin(ang)
            sc = 1.0 - 0.13 * (1.0 - ca)
            yv = y_wall_1 + bevel_r * sa
            pts_list.append(np.stack([hx * sc, np.full(n_perim, yv, np.float32), hz * sc], 1))
            nrm_list.append(unit(np.stack([nx * ca, np.full(n_perim, sa, np.float32), nz * ca], 1)))

    # Bottom flat heart floor cap
    if bevel_bot:
        bx, bz, _ = sample_heart_fill(0.0, 0.87, dr=0.045, perim_base=140)
        pts_list.append(np.stack([bx, np.full_like(bx, y0), bz], 1))
        nrm_list.append(np.tile(np.array([0.0, -1.0, 0.0], np.float32), (len(bx), 1)))

    # Top gently domed plush heart lid cap
    if bevel_top:
        tx, tz, tr = sample_heart_fill(0.0, 0.87, dr=0.030, perim_base=180)
        rn = tr / 0.87
        ty = y1 + 0.022 * (1.0 - rn * rn)
        pts_list.append(np.stack([tx, ty, tz], 1))
        nrm_list.append(unit(np.stack([0.16 * tx, np.ones_like(tx), 0.16 * tz], 1)))

    return np.concatenate(pts_list).astype(np.float32), np.concatenate(nrm_list).astype(np.float32)


def make_tube(curve, radii, around=12):
    c = np.asarray(curve, np.float32)
    r_arr = np.broadcast_to(np.asarray(radii, np.float32), (len(c),))
    tan = unit(np.gradient(c, axis=0))
    ref = np.where(np.abs(tan[:, 2:3]) < 0.85, np.array([0.0, 0.0, 1.0], np.float32), np.array([1.0, 0.0, 0.0], np.float32))
    b1 = unit(np.cross(tan, ref))
    b2 = unit(np.cross(tan, b1))
    th = np.linspace(0.0, TAU, around, endpoint=False, dtype=np.float32)
    nrm = b1[:, None, :] * np.cos(th)[None, :, None] + b2[:, None, :] * np.sin(th)[None, :, None]
    p = c[:, None, :] + r_arr[:, None, None] * nrm
    return p.reshape(-1, 3).astype(np.float32), nrm.reshape(-1, 3).astype(np.float32)


def sample_triangle(a, b, c, center_ref, steps=16):
    u = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    U, V = np.meshgrid(u, u)
    ok = (U + V) <= 1.0001
    ua, va = U[ok], V[ok]
    pts = a[None] + ua[:, None] * (b - a)[None] + va[:, None] * (c - a)[None]
    n = unit(np.cross(b - a, c - a))
    centroid = (a + b + c) / 3.0
    if float(n @ (centroid - center_ref)) < 0.0:
        n = -n
    return pts.astype(np.float32), np.broadcast_to(n, pts.shape).copy()


def build_box_base():
    pts, nrms, mats, cols, parts, apps, pops, cens = [], [], [], [], [], [], [], []

    def add(p, n, mat, col, part, app, pop=False, cen=None):
        m = len(p)
        pts.append(p.astype(np.float32))
        nrms.append(n.astype(np.float32))
        mats.append(np.full(m, mat, np.int32))
        cols.append(col.astype(np.float32) if np.ndim(col) == 2 else np.tile(col, (m, 1)).astype(np.float32))
        parts.append(np.full(m, part, np.int32) if np.ndim(part) == 0 else part.astype(np.int32))
        apps.append(np.full(m, app, np.float32) if np.ndim(app) == 0 else app.astype(np.float32))
        pops.append(np.full(m, pop, dtype=bool))
        cens.append(p.astype(np.float32) if cen is None else np.tile(np.asarray(cen, np.float32), (m, 1)))

    # 1. Beveled burgundy velvet heart base exterior + gold lip trim
    bp, bn = make_beveled_heart_shell(Y_BOT, Y_SPLIT, BEVEL_R, bevel_bot=True, bevel_top=False)
    is_gold = bp[:, 1] > (Y_SPLIT - 0.022)
    b_app = T_BUILD[0] + (T_BUILD[1] - T_BUILD[0]) * np.clip((bp[:, 1] - Y_BOT) / (Y_TOP - Y_BOT), 0.0, 1.0)
    add(bp[~is_gold], bn[~is_gold], VELVET, VELVET_OUT, 10, b_app[~is_gold])
    add(bp[is_gold], bn[is_gold], GOLD_M, GOLD_COL, 11, T_TRIM)

    # 2. Top heart bevel collar with gold inner lip framing the cushion
    rx, rz, rr = sample_heart_fill(0.83, 0.99, dr=0.022, perim_base=190)
    rp = np.stack([rx, np.full_like(rx, Y_SPLIT - 0.004), rz], 1)
    rn = np.tile(np.array([0.0, 1.0, 0.0], np.float32), (len(rp), 1))
    gold_inlay = rr < 0.885
    add(rp[~gold_inlay], rn[~gold_inlay], VELVET, VELVET_OUT * 0.92, 10, T_BUILD[0] + 0.60 * (T_BUILD[1] - T_BUILD[0]))
    add(rp[gold_inlay], rn[gold_inlay], GOLD_M, GOLD_COL, 11, T_TRIM)

    # 3. Plush pillowed heart-shaped velvet cushion with dark center ring slot
    cx_f, cz_f, cr_f = sample_heart_fill(0.0, 0.84, dr=0.028, perim_base=175)
    pillow = 0.048 * (1.0 - (cr_f / 0.86) ** 2)
    slot = (np.abs(cx_f) < 0.16) & (np.abs(cz_f - RING_LOCAL_Z) < 0.032)
    cy_f = Y_SPLIT - 0.068 + pillow - np.where(slot, 0.034, 0.0)
    cp = np.stack([cx_f, cy_f, cz_f], 1)
    cn = unit(np.stack([0.22 * cx_f, np.ones_like(cx_f), 0.22 * cz_f], 1))
    ccol = np.where(slot[:, None], VELVET_IN * 0.45, CUSHION_COL)
    add(cp, cn, CUSHION, ccol, 12, T_BUILD[0] + 0.55 * (T_BUILD[1] - T_BUILD[0]))

    # 4. Polished gold push-clasp nestled at the front tip of the heart
    clasp_c = np.array([0.0, Y_SPLIT - 0.052, Z_TIP + 0.006], np.float32)
    s_cl = fib_sphere(240)
    cl_p = clasp_c + s_cl * np.array([0.044, 0.024, 0.022], np.float32)
    cl_n = unit(s_cl / np.array([0.044, 0.024, 0.022], np.float32))
    add(cl_p, cl_n, CLASP, GOLD_COL, 13, T_TRIM + 0.06, pop=True, cen=clasp_c)

    # 5. Twin brass hinge barrels tangent to the back of the two heart lobes
    for sgn in (-1.0, 1.0):
        sx = sgn * LOBE_X
        hc = np.array([sx, Y_SPLIT, Z_BACK - 0.008], np.float32)
        h_curve = np.stack(
            [
                np.linspace(sx - 0.058, sx + 0.058, 10, dtype=np.float32),
                np.full(10, Y_SPLIT, np.float32),
                np.full(10, Z_BACK - 0.008, np.float32),
            ],
            1,
        )
        hp, hn = make_tube(h_curve, 0.017, around=10)
        add(hp, hn, GOLD_M, GOLD_COL, 14, T_TRIM, pop=True, cen=hc)

    return dict(
        p=np.concatenate(pts),
        n=np.concatenate(nrms),
        mat=np.concatenate(mats),
        col=np.concatenate(cols),
        part=np.concatenate(parts),
        app=np.concatenate(apps),
        pop=np.concatenate(pops),
        cen=np.concatenate(cens),
    )


def build_box_lid():
    pts, nrms, mats, cols, parts, apps, pops, cens = [], [], [], [], [], [], [], []

    def add(p, n, mat, col, part, app, pop=False, cen=None):
        m = len(p)
        pts.append(p.astype(np.float32))
        nrms.append(n.astype(np.float32))
        mats.append(np.full(m, mat, np.int32))
        cols.append(col.astype(np.float32) if np.ndim(col) == 2 else np.tile(col, (m, 1)).astype(np.float32))
        parts.append(np.full(m, part, np.int32) if np.ndim(part) == 0 else part.astype(np.int32))
        apps.append(np.full(m, app, np.float32) if np.ndim(app) == 0 else app.astype(np.float32))
        pops.append(np.full(m, pop, dtype=bool))
        cens.append(p.astype(np.float32) if cen is None else np.tile(np.asarray(cen, np.float32), (m, 1)))

    # 1. Beveled burgundy velvet heart lid exterior + gold seam trim
    lp, ln = make_beveled_heart_shell(Y_SPLIT, Y_TOP, BEVEL_R, bevel_bot=False, bevel_top=True)
    is_gold = lp[:, 1] < (Y_SPLIT + 0.022)
    l_app = T_BUILD[0] + (T_BUILD[1] - T_BUILD[0]) * np.clip((lp[:, 1] - Y_BOT) / (Y_TOP - Y_BOT), 0.0, 1.0)
    add(lp[~is_gold], ln[~is_gold], VELVET, VELVET_OUT, 20, l_app[~is_gold])
    add(lp[is_gold], ln[is_gold], GOLD_M, GOLD_COL, 21, T_TRIM)

    # 2. Deep-plum velvet heart interior lining with a gold heart-shaped border
    ix, iz, ir = sample_heart_fill(0.0, 0.94, dr=0.028, perim_base=180)
    dome_y = Y_SPLIT + 0.016 + 0.022 * (1.0 - (ir / 0.96) ** 2)
    ip = np.stack([ix, dome_y, iz], 1)
    inrm = np.tile(np.array([0.0, -1.0, 0.0], np.float32), (len(ip), 1))
    outer_rim = ir > 0.855
    gold_heart = (ir >= 0.775) & (ir <= 0.835)
    inner_vel = ~(outer_rim | gold_heart)
    add(ip[inner_vel], inrm[inner_vel], LINING, VELVET_IN, 22, T_BUILD[1] - 0.15)
    add(ip[outer_rim], inrm[outer_rim], VELVET, VELVET_OUT * 0.85, 20, T_BUILD[1] - 0.15)
    add(ip[gold_heart], inrm[gold_heart], GOLD_M, GOLD_COL, 23, T_TRIM)

    return dict(
        p=np.concatenate(pts),
        n=np.concatenate(nrms),
        mat=np.concatenate(mats),
        col=np.concatenate(cols),
        part=np.concatenate(parts),
        app=np.concatenate(apps),
        pop=np.concatenate(pops),
        cen=np.concatenate(cens),
    )


def build_diamond_ring():
    pts, nrms, mats, cols, parts = [], [], [], [], []
    flare_anchors = []

    def add(p, n, mat, col, part):
        m = len(p)
        pts.append(p.astype(np.float32))
        nrms.append(n.astype(np.float32))
        mats.append(np.full(m, mat, np.int32))
        cols.append(col.astype(np.float32) if np.ndim(col) == 2 else np.tile(col, (m, 1)).astype(np.float32))
        parts.append(np.full(m, part, np.int32))

    # 1. Sculpted 18K Gold Cathedral Band
    R_BAND = 0.21
    nu, nv = 128, 22
    u = np.linspace(0.0, TAU, nu, endpoint=False, dtype=np.float32)
    v = np.linspace(0.0, TAU, nv, endpoint=False, dtype=np.float32)
    U, V = np.meshgrid(u, v, indexing="ij")

    open_gap = np.abs(((U[:, 0] - math.pi * 0.5 + math.pi) % TAU) - math.pi) > 0.20
    U, V = U[open_gap], V[open_gap]

    top_prox = np.exp(-((((((U - math.pi * 0.5 + math.pi) % TAU) - math.pi) / 0.55)) ** 2))
    rx_t = 0.022 + 0.008 * (1.0 - top_prox)
    rz_t = 0.036 - 0.008 * top_prox

    cx = R_BAND * np.cos(U)
    cy = R_BAND * np.sin(U)
    rad_x, rad_y = np.cos(U), np.sin(U)
    px = cx + rx_t * np.cos(V) * rad_x
    py = cy + rx_t * np.cos(V) * rad_y
    pz = rz_t * np.sin(V)
    nx = (np.cos(V) / rx_t) * rad_x
    ny = (np.cos(V) / rx_t) * rad_y
    nz = np.sin(V) / rz_t

    band_p = np.stack([px, py, pz], -1).reshape(-1, 3)
    band_n = unit(np.stack([nx, ny, nz], -1).reshape(-1, 3))
    add(band_p, band_n, GOLD_M, GOLD_COL, 100)

    # 2. Pavé micro-diamonds along the cathedral shoulders
    pave_s = fib_sphere(36)
    for sgn in (-1.0, 1.0):
        for ang_off in (0.30, 0.44, 0.58, 0.72):
            ang = math.pi * 0.5 + sgn * ang_off
            sc = np.array([(R_BAND + 0.023) * math.cos(ang), (R_BAND + 0.023) * math.sin(ang), 0.0], np.float32)
            add(sc + pave_s * 0.013, pave_s, PAVE, WHITE, 105)

    # 3. Gold Gallery Ring & 6 Curved Prongs
    y_girdle = R_BAND + 0.115
    R_DIAM = 0.148
    ga = np.linspace(0.0, TAU, 48, endpoint=False, dtype=np.float32)
    g_curve = np.stack([0.072 * np.cos(ga), np.full_like(ga, R_BAND + 0.015), 0.072 * np.sin(ga)], 1)
    g_curve = np.vstack([g_curve, g_curve[0:1]])
    gp, gn = make_tube(g_curve, 0.013, around=10)
    add(gp, gn, GOLD_M, GOLD_COL, 101)

    for k in range(6):
        pa = TAU * k / 6.0 + math.pi / 6.0
        ca, sa = math.cos(pa), math.sin(pa)
        p0 = np.array([0.068 * ca, R_BAND + 0.005, 0.068 * sa], np.float32)
        p1 = np.array([(R_DIAM + 0.014) * ca, y_girdle - 0.010, (R_DIAM + 0.014) * sa], np.float32)
        p2 = np.array([(R_DIAM - 0.018) * ca, y_girdle + 0.042, (R_DIAM - 0.018) * sa], np.float32)
        u_p = np.linspace(0.0, 1.0, 18, dtype=np.float32)[:, None]
        om = 1.0 - u_p
        p_curve = (om * om) * p0 + 2.0 * om * u_p * p1 + (u_p * u_p) * p2
        pr_p, pr_n = make_tube(p_curve, np.linspace(0.015, 0.010, 18), around=8)
        add(pr_p, pr_n, GOLD_M, GOLD_COL, 102)
        add(p2 + fib_sphere(24) * 0.012, fib_sphere(24), GOLD_M, GOLD_COL, 102)

    # 4. Flat-Faceted Round-Brilliant Cut 3D Diamond
    y_culet = y_girdle - 0.132
    y_table = y_girdle + 0.064
    r_table = 0.58 * R_DIAM
    r_star = 0.80 * R_DIAM
    y_star = y_girdle + 0.036

    center_d = np.array([0.0, y_girdle - 0.02, 0.0], np.float32)
    culet = np.array([0.0, y_culet, 0.0], np.float32)
    top_center = np.array([0.0, y_table, 0.0], np.float32)

    N_FAC = 8
    g_ring = np.array([[R_DIAM * math.cos(TAU * i / N_FAC), y_girdle, R_DIAM * math.sin(TAU * i / N_FAC)] for i in range(N_FAC)], np.float32)
    g_mid = np.array([[R_DIAM * math.cos(TAU * (i + 0.5) / N_FAC), y_girdle, R_DIAM * math.sin(TAU * (i + 0.5) / N_FAC)] for i in range(N_FAC)], np.float32)
    t_ring = np.array([[r_table * math.cos(TAU * i / N_FAC), y_table, r_table * math.sin(TAU * i / N_FAC)] for i in range(N_FAC)], np.float32)
    s_ring = np.array([[r_star * math.cos(TAU * (i + 0.5) / N_FAC), y_star, r_star * math.sin(TAU * (i + 0.5) / N_FAC)] for i in range(N_FAC)], np.float32)

    fid = 2000
    for i in range(N_FAC):
        tp, tn = sample_triangle(top_center, t_ring[i], t_ring[(i + 1) % N_FAC], center_d, steps=16)
        add(tp, tn, DIAMOND, DIAMOND_BASE, fid)
    flare_anchors.append((top_center.copy(), np.array([0.0, 1.0, 0.0], np.float32), 0))
    fid += 1

    for i in range(N_FAC):
        inext = (i + 1) % N_FAC
        iprev = (i - 1) % N_FAC

        p_s, n_s = sample_triangle(t_ring[i], t_ring[inext], s_ring[i], center_d, steps=15)
        add(p_s, n_s, DIAMOND, DIAMOND_BASE, fid)
        flare_anchors.append(((t_ring[i] + t_ring[inext] + s_ring[i]) / 3.0, n_s[0], (i + 1) % len(PRISM_COLS)))
        fid += 1

        p_b1, n_b1 = sample_triangle(t_ring[i], s_ring[iprev], g_ring[i], center_d, steps=15)
        add(p_b1, n_b1, DIAMOND, DIAMOND_BASE, fid)
        flare_anchors.append(((t_ring[i] + s_ring[iprev] + g_ring[i]) / 3.0, n_b1[0], (i + 2) % len(PRISM_COLS)))
        fid += 1

        p_b2, n_b2 = sample_triangle(t_ring[i], g_ring[i], s_ring[i], center_d, steps=15)
        add(p_b2, n_b2, DIAMOND, DIAMOND_BASE, fid)
        fid += 1

        p_u1, n_u1 = sample_triangle(s_ring[i], g_ring[i], g_mid[i], center_d, steps=13)
        add(p_u1, n_u1, DIAMOND, DIAMOND_BASE, fid)
        fid += 1
        p_u2, n_u2 = sample_triangle(s_ring[i], g_mid[i], g_ring[inext], center_d, steps=13)
        add(p_u2, n_u2, DIAMOND, DIAMOND_BASE, fid)
        fid += 1

        p_p1, n_p1 = sample_triangle(culet, g_ring[i], g_mid[i], center_d, steps=16)
        add(p_p1, n_p1, DIAMOND, DIAMOND_BASE * 0.94, fid)
        fid += 1
        p_p2, n_p2 = sample_triangle(culet, g_mid[i], g_ring[inext], center_d, steps=16)
        add(p_p2, n_p2, DIAMOND, DIAMOND_BASE * 0.94, fid)
        fid += 1

    return (
        dict(
            p=np.concatenate(pts),
            n=np.concatenate(nrms),
            mat=np.concatenate(mats),
            col=np.concatenate(cols),
            part=np.concatenate(parts),
        ),
        flare_anchors,
    )


def build_tabletop():
    # Heart-contoured soft reflection halo beneath the velvet heart box
    tx, tz, tr = sample_heart_fill(0.95, 2.25, dr=0.065, perim_base=170)
    pts = np.stack([tx, np.full_like(tx, Y_BOT - 0.008), tz], 1)
    fade = np.exp(-(((tr - 1.00) / 0.65) ** 2))
    ring_hi = np.exp(-(((tr - 1.18) / 0.13) ** 2))
    col = VELVET_OUT * (0.48 * fade)[:, None] + GOLD_COL * (0.30 * ring_hi)[:, None]
    return pts.astype(np.float32), (0.35 * fade + 0.28 * ring_hi).astype(np.float32), col.astype(np.float32)


BOX_BASE = build_box_base()
BOX_LID = build_box_lid()
RING_GEO, FLARE_ANCHORS = build_diamond_ring()
TABLE_P, TABLE_LUM, TABLE_COL = build_tabletop()

# Background stars, heart-shaped beam origin points & rising golden diamond dust
_RNG = np.random.default_rng(2026)
SKY = _RNG.random((140, 3))
DUST = _RNG.random((95, 5))

_bx, _bz, _ = sample_heart_fill(0.08, 0.72, dr=0.09, perim_base=36)
_pick_b = _RNG.choice(len(_bx), size=min(76, len(_bx)), replace=False)
BEAM_ORIG_X = _bx[_pick_b]
BEAM_ORIG_Z = _bz[_pick_b]
BEAM_META = _RNG.random((len(_pick_b), 2)).astype(np.float32)

FOCAL = 3.25
MIDDLE = 0.53


def auto_camera(t):
    # Slightly higher pitch during closed & opening beats so the heart silhouette shines clearly
    q_turn = span(t, T_TURN)
    q_open = span(t, T_OPEN)
    q_in = span(t, T_MACRO_IN)
    q_out = span(t, T_MACRO_OUT)
    macro = q_in * (1.0 - q_out)

    dist = 4.55 - 0.25 * q_open - 2.30 * macro
    pitch = math.radians(21.0 + 5.0 * q_turn - 4.5 * q_open - 7.0 * macro)
    target_y = -0.10 + 0.18 * q_open + 0.36 * macro
    cam_yaw = 0.16 * math.sin(math.pi * q_in) * macro
    return dist, pitch, target_y, cam_yaw, macro


def camera_basis(dist, pitch, target_pos, cam_yaw):
    r_xz = dist * math.cos(pitch)
    eye = np.array(
        [
            target_pos[0] + r_xz * math.sin(cam_yaw),
            target_pos[1] + dist * math.sin(pitch),
            target_pos[2] + r_xz * math.cos(cam_yaw),
        ],
        np.float32,
    )
    fwd = unit(target_pos - eye)
    right = unit(np.cross(fwd, np.array([0.0, 1.0, 0.0], np.float32)))
    up = np.cross(right, fwd)
    return eye, right, up, fwd


_HASH = {}


def get_hash(rows, cols):
    if (rows, cols) not in _HASH:
        r, c = np.mgrid[0:rows, 0:cols]
        _HASH[rows, cols] = (r * 7919 + c * 104729) % 9973
    return _HASH[rows, cols]


def draw_prism_flare(char, col, glow_m, steady, cy, cx, reach, rgb, strength=1.0):
    rows, cols = char.shape
    for dist in range(1, reach + 1):
        fade = (1.0 - dist / (reach + 1)) * strength
        arms = [(0, 1, "-"), (0, -1, "-"), (1, 0, "|"), (-1, 0, "|")]
        if dist <= max(1, reach // 2):
            arms += [(1, 1, "\\"), (-1, -1, "\\"), (1, -1, "/"), (-1, 1, "/")]
        for dy, dx, ch in arms:
            yy, xx = cy + dy * dist, cx + dx * dist * (2 if dy == 0 else 1)
            k = fade * (0.72 if dx and dy else 1.0)
            if 0 <= yy < rows and 0 <= xx < cols and col[yy, xx].max() < k * 1.15:
                char[yy, xx] = C(ch)
                col[yy, xx] = np.clip(rgb * k, 0.0, 1.4)
                glow_m[yy, xx] = True
                steady[yy, xx] = False
    if 0 <= cy < rows and 0 <= cx < cols:
        char[cy, cx] = C("*")
        col[cy, cx] = np.clip(WHITE * (1.35 * strength), 0.0, 1.4)
        glow_m[cy, cx] = True
        steady[cy, cx] = False


def frame(t, auto_cam, extra_yaw, extra_pitch, extra_dist, cols, rows, cw, ch):
    aspect = (cols * cw) / (rows * ch)

    q_turn = span(t, T_TURN)
    q_open = span(t, T_OPEN)
    q_rise = span(t, T_RISE)

    box_yaw = -0.44 * q_turn
    R_box = rot_y(box_yaw)
    lid_angle = math.radians(104.0) * q_open
    R_lid = rot_x(-lid_angle)

    ring_pos_y = -0.22 + 0.47 * q_rise + 0.015 * math.sin(t * 2.4) * q_rise
    ring_local_off = np.array([0.0, 0.0, RING_LOCAL_Z], np.float32) @ R_box.T
    ring_offset = np.array([ring_local_off[0], ring_pos_y, ring_local_off[2]], np.float32)

    if auto_cam:
        dist, pitch, target_y, cam_yaw, macro = auto_camera(t)
    else:
        dist, pitch, target_y, cam_yaw, macro = 4.35, math.radians(22.0), 0.04, 0.0, 0.0

    dist = float(np.clip(dist + extra_dist, 1.85, 5.80))
    pitch = float(np.clip(pitch + extra_pitch, math.radians(2.0), math.radians(50.0)))
    cam_yaw += extra_yaw

    target_pos = np.array([ring_offset[0] * macro, target_y, ring_offset[2] * macro], np.float32)
    eye, right, up, fwd = camera_basis(dist, pitch, target_pos, cam_yaw)
    view = (-fwd).astype(np.float32)

    def proj(pts):
        rel = pts - eye
        x = rel @ right
        y = rel @ up
        z = rel @ fwd
        zz = np.maximum(z, 0.15)
        return (0.5 + x / zz * FOCAL * 0.5 / aspect) * cols, (MIDDLE - y / zz * FOCAL * 0.5) * rows, z

    # 1. Assemble Heart Base, Hinged Heart Lid & Rising Spinning Diamond Ring
    P_list, N_list, M_list, C_list, K_list, F_list, SP_list = [], [], [], [], [], [], []

    def append_box_geo(geo, M_local=None, pivot=None):
        vis = t >= geo["app"]
        if not vis.any():
            return
        p = geo["p"][vis].copy()
        n = geo["n"][vis].copy()
        app = geo["app"][vis]
        age = t - app
        pop = geo["pop"][vis]

        pf = pop & (age < FLASH)
        if pf.any():
            g = smooth(age[pf] / 0.20) * (1.0 + 0.25 * np.clip(1.0 - age[pf] / FLASH, 0.0, 1.0) ** 2)
            cen = geo["cen"][vis][pf]
            p[pf] = cen + (p[pf] - cen) * g[:, None]

        if M_local is not None:
            p = (p - pivot) @ M_local.T + pivot
            n = n @ M_local.T

        p = p @ R_box.T
        n = n @ R_box.T

        flash = np.where(pop, np.clip(1.0 - age / FLASH, 0.0, 1.0) ** 2, 0.0).astype(np.float32)
        sparks = (~pop) & (age < 0.11) & (geo["mat"][vis] == VELVET)

        P_list.append(p)
        N_list.append(n)
        M_list.append(geo["mat"][vis])
        C_list.append(geo["col"][vis])
        K_list.append(geo["part"][vis])
        F_list.append(flash)
        SP_list.append(sparks)

    append_box_geo(BOX_BASE)
    append_box_geo(BOX_LID, M_local=R_lid, pivot=HINGE)

    ring_tilt = math.radians(12.0) * q_rise
    ring_spin = 0.22 + max(0.0, t - T_RISE[0]) * 0.72 * smooth((t - T_RISE[0]) / 1.4)
    R_ring = (R_box @ rot_y(ring_spin) @ rot_x(ring_tilt)).astype(np.float32)

    if q_open > 0.04:
        rp = RING_GEO["p"] @ R_ring.T + ring_offset
        rn = RING_GEO["n"] @ R_ring.T
        r_fl = float(np.clip(1.0 - max(t - (T_OPEN[0] + 0.6), 0.0) / 0.8, 0.0, 1.0) ** 2) * 0.45
        P_list.append(rp)
        N_list.append(rn)
        M_list.append(RING_GEO["mat"])
        C_list.append(RING_GEO["col"])
        K_list.append(RING_GEO["part"])
        F_list.append(np.full(len(rp), r_fl, np.float32))
        SP_list.append(np.zeros(len(rp), dtype=bool))

    char = np.zeros((rows, cols), np.int32)
    col = np.zeros((rows, cols, 3), np.float32)
    dep = np.full((rows, cols), 99.0, np.float32)
    glow_m = np.zeros((rows, cols), dtype=bool)
    steady = np.ones((rows, cols), dtype=bool)

    key = unit(-0.44 * right + 0.74 * up + 0.62 * view)
    fill = unit(0.68 * right + 0.30 * up + 0.42 * view)
    sweep = unit(math.sin(t * 0.85) * 0.85 * right + 0.45 * up + 0.65 * view)
    half_k = unit(key + view)
    half_f = unit(fill + view)
    half_s = unit(sweep + view)

    body = np.zeros((rows, cols), dtype=bool)
    if P_list:
        P = np.concatenate(P_list)
        N = np.concatenate(N_list)
        MAT = np.concatenate(M_list)
        RGB = np.concatenate(C_list)
        PART = np.concatenate(K_list)
        FL = np.concatenate(F_list)
        SP = np.concatenate(SP_list)

        back = (N @ view) < 0.0
        side = np.where(back, np.float32(-1.0), np.float32(1.0))
        nf = N * side[:, None]

        diff = np.clip(nf @ key, 0.0, 1.0)
        fill_d = np.clip(nf @ fill, 0.0, 1.0)
        cos_v = np.clip(nf @ view, 0.0, 1.0)
        rim = (1.0 - cos_v) ** 2.2

        sk = np.clip(nf @ half_k, 0.0, 1.0)
        sf = np.clip(nf @ half_f, 0.0, 1.0)
        ss = np.clip(nf @ half_s, 0.0, 1.0)
        sp_gold = (sk ** 20) + 0.65 * (sf ** 16) + 0.55 * (ss ** 18)
        sp_diam = (sk ** 28) + 0.85 * (sf ** 24) + 0.90 * (ss ** 26)

        rgb = RGB.copy()
        lum = 0.46 + 0.54 * diff + 0.16 * fill_d

        is_vel = (MAT == VELVET) | (MAT == LINING) | (MAT == CUSHION)
        if is_vel.any():
            cav_c = np.array([ring_local_off[0], Y_SPLIT + 0.05, ring_local_off[2]], np.float32)
            cavity_dist = np.linalg.norm(P[is_vel] - cav_c, axis=1)
            warm_spill = q_open * np.exp(-(cavity_dist ** 2) / 0.36)
            lum[is_vel] = 0.40 + 0.48 * diff[is_vel] + 0.14 * fill_d[is_vel] + 0.48 * rim[is_vel] + 0.38 * warm_spill
            rgb[is_vel] = (
                rgb[is_vel]
                + VELVET_RIM * (0.34 * rim[is_vel])[:, None]
                + BEAM_COL * (0.22 * warm_spill)[:, None]
            )

        is_gold = (MAT == GOLD_M) | (MAT == CLASP)
        if is_gold.any():
            lum[is_gold] = 0.54 + 0.50 * diff[is_gold] + 0.22 * fill_d[is_gold] + 0.95 * sp_gold[is_gold] + 0.26 * rim[is_gold]
            rgb[is_gold] = rgb[is_gold] + (WHITE - rgb[is_gold]) * np.clip(0.65 * sp_gold[is_gold], 0.0, 0.78)[:, None]

        is_diam = (MAT == DIAMOND) | (MAT == PAVE)
        if is_diam.any():
            ang_disp = np.arctan2(nf[is_diam, 0], nf[is_diam, 2] + 1e-4) + nf[is_diam, 1] * 2.2
            fire_r = 0.5 + 0.5 * np.sin(ang_disp * 3.0)
            fire_g = 0.5 + 0.5 * np.sin(ang_disp * 3.0 + 2.1)
            fire_b = 0.5 + 0.5 * np.sin(ang_disp * 3.0 + 4.2)
            disp_col = np.stack([0.65 + 0.35 * fire_r, 0.72 + 0.28 * fire_g, 0.80 + 0.20 * fire_b], 1)

            fres = (1.0 - cos_v[is_diam]) ** 1.6
            fire_amt = np.clip(0.45 * fres + 0.85 * sp_diam[is_diam], 0.0, 1.0)
            lum[is_diam] = 0.66 + 0.42 * diff[is_diam] + 0.38 * fres + 1.35 * sp_diam[is_diam]
            rgb[is_diam] = rgb[is_diam] * (1.0 - 0.55 * fire_amt)[:, None] + disp_col * (0.55 * fire_amt)[:, None]
            rgb[is_diam] = rgb[is_diam] + (WHITE - rgb[is_diam]) * np.clip(0.85 * sp_diam[is_diam], 0.0, 0.90)[:, None]

        if np.any(FL > 0.01):
            rgb = rgb + (WHITE - np.clip(rgb, 0.0, 1.0)) * (0.75 * FL)[:, None]
            lum = lum + 0.60 * FL

        sx, sy, z = proj(P)
        ok = np.flatnonzero((sx >= 0) & (sx < cols) & (sy >= 0) & (sy < rows) & (z > 0.2))
        if len(ok):
            cell = sy[ok].astype(int) * cols + sx[ok].astype(int)
            order = np.argsort(-z[ok])
            gi = np.full(rows * cols, -1, np.int32)
            gi[cell[order]] = ok[order]
            gi = gi.reshape(rows, cols)

            body = gi >= 0
            bp = np.pad(body, 1, constant_values=False)
            n_cnt = bp[:-2, 1:-1].astype(np.int8) + bp[2:, 1:-1] + bp[1:-1, :-2] + bp[1:-1, 2:]
            holes = (~body) & (n_cnt >= 3)
            if holes.any():
                hy, hx = np.nonzero(holes)
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = np.clip(hy + dy, 0, rows - 1), np.clip(hx + dx, 0, cols - 1)
                    fm = (gi[hy, hx] < 0) & (gi[ny, nx] >= 0)
                    if fm.any():
                        gi[hy[fm], hx[fm]] = gi[ny[fm], nx[fm]]
                body = gi >= 0

            g = np.maximum(gi, 0)
            dep = np.where(body, z[g], 99.0)
            prt = np.where(body, PART[g], -1)
            mat_g = np.where(body, MAT[g], -1)
            lum_g = np.where(body, lum[g], 0.0)
            rgb_g = np.where(body[..., None], rgb[g], 0.0)
            sp_g = np.where(body, SP[g], False)

            solid = body & OUTLINED[np.maximum(mat_g, 0)]
            pp = np.pad(prt, 1, constant_values=-1)
            pd = np.pad(dep, 1, constant_values=99.0)
            pm = np.pad(mat_g, 1, constant_values=-1)
            edge = np.zeros_like(body)
            gx = np.zeros((rows, cols), np.float32)
            gy = np.zeros((rows, cols), np.float32)

            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == dy == 0:
                        continue
                    nb = pp[1 + dy : rows + 1 + dy, 1 + dx : cols + 1 + dx]
                    nz = pd[1 + dy : rows + 1 + dy, 1 + dx : cols + 1 + dx]
                    nm = pm[1 + dy : rows + 1 + dy, 1 + dx : cols + 1 + dx]
                    other = (nb >= 0) & (nb != prt)
                    seam = HARD[np.maximum(mat_g, 0)] & other & HARD[np.maximum(nm, 0)] & (prt < nb)
                    facet_edge = (mat_g == DIAMOND) & (nm == DIAMOND) & (nb != prt) & (prt < nb)
                    out = solid & ((nb < 0) | (other & (nz > dep + 0.045)) | seam | facet_edge)
                    gx += dx * out
                    gy += dy * out
                    if dx == 0 or dy == 0:
                        edge |= out

            h = get_hash(rows, cols)
            level = np.clip(((lum_g - 0.34) * 3.5).astype(int), 0, 3)
            pool_g = POOL_FOR[np.maximum(mat_g, 0)]
            inside = FILL[pool_g, level, h % 12]

            char = np.where(body, np.where(edge, outline_letter(gx, gy), inside), 0)
            diam_hot = body & ((mat_g == DIAMOND) | (mat_g == PAVE)) & (lum_g > 1.38)
            char = np.where(diam_hot, C("*"), char)
            char = np.where(sp_g, C("*"), char)

            bright = np.where(edge, np.maximum(0.95, lum_g), np.clip(0.55 + 0.56 * lum_g / 0.9, 0.55, 1.38))
            col = np.where(body[..., None], np.clip(rgb_g * bright[..., None], 0.0, 1.40), 0.0)
            col = np.where(sp_g[..., None], GOLD_COL * 1.32, col)

            glow_m = body & (
                diam_hot
                | sp_g
                | (mat_g == PAVE)
                | ((mat_g == DIAMOND) & (lum_g > 1.05))
                | (((mat_g == GOLD_M) | (mat_g == CLASP)) & (lum_g > 1.15))
            )

    # 2. Heart-Contoured Reflective Tabletop Halo beneath the box
    t_fade = span(t, (0.0, 0.9))
    if t_fade > 0.02:
        tx, ty, tz = proj(TABLE_P @ R_box.T)
        tix, tiy = tx.astype(int), ty.astype(int)
        tok = (tix >= 0) & (tix < cols) & (tiy >= 0) & (tiy < rows) & (tz > 0.2)
        tix, tiy, tz, tl, tc = tix[tok], tiy[tok], tz[tok], TABLE_LUM[tok], TABLE_COL[tok]
        free_t = (~body[tiy, tix]) & (tz < dep[tiy, tix])
        tix, tiy, tl, tc = tix[free_t], tiy[free_t], tl[free_t], tc[free_t]
        char[tiy, tix] = np.where(tl > 0.36, C("-"), C("."))
        col[tiy, tix] = tc * (0.85 * t_fade)

    # 3. Twinkling Distant Studio Stars
    s_fade = span(t, (0.0, 0.8))
    if s_fade > 0.02:
        sk_x = ((SKY[:, 0] + 0.004 * np.sin(t * 0.6 + SKY[:, 2] * 30.0)) % 1.0 * cols).astype(int)
        sk_y = (SKY[:, 1] * int(rows * 0.82)).astype(int)
        ok_s = char[sk_y, sk_x] == 0
        sk_x, sk_y, sp_s = sk_x[ok_s], sk_y[ok_s], SKY[ok_s, 2]
        tw = (0.16 + 0.64 * (np.clip(np.sin(t * (1.0 + 2.0 * sp_s) + sp_s * 50.0), 0.0, 1.0) ** 3)) * s_fade
        char[sk_y, sk_x] = np.where(tw < 0.34, C("."), np.where(tw < 0.62, C("+"), C("*")))
        scol = np.where((sp_s > 0.65)[:, None], GOLD_COL, WHITE)
        col[sk_y, sk_x] = scol * tw[:, None]
        glow_m[sk_y, sk_x] = tw > 0.56

    # 4. Golden Volumetric Light Beam spilling out of the heart cavity
    if q_open > 0.06:
        beam_strength = q_open * (0.92 + 0.08 * math.sin(t * 2.6))
        u_s = np.linspace(0.04, 1.0, 20, dtype=np.float32)
        b_pts, b_ch, b_k = [], [], []
        for r_i in range(len(BEAM_ORIG_X)):
            rx0, rz0 = float(BEAM_ORIG_X[r_i]), float(BEAM_ORIG_Z[r_i])
            ph, bright_r = float(BEAM_META[r_i, 0]), float(BEAM_META[r_i, 1])
            flare = 1.0 + 1.45 * u_s
            px = rx0 * flare
            py = Y_SPLIT - 0.04 + 1.15 * u_s
            pz = rz0 * flare + 0.18 * u_s
            shimmer = 0.60 + 0.40 * math.sin(t * (1.8 + 1.4 * ph) + r_i * 1.7)
            k = ((1.0 - u_s) ** 1.35) * (0.28 + 0.40 * bright_r) * shimmer * beam_strength
            b_pts.append(np.stack([px, py, pz], 1))
            b_k.append(k)
            b_ch.append(np.where(u_s < 0.35, C(":"), C(".")))

        bp_all = np.concatenate(b_pts).astype(np.float32) @ R_box.T
        bk_all = np.concatenate(b_k).astype(np.float32)
        bc_all = np.concatenate(b_ch)

        bx, by, bz = proj(bp_all)
        bix, biy = bx.astype(int), by.astype(int)
        bok = (bix >= 0) & (bix < cols) & (biy >= 0) & (biy < rows) & (bz > 0.2) & (bk_all > 0.07)
        bix, biy, bz, bk_all, bc_all = bix[bok], biy[bok], bz[bok], bk_all[bok], bc_all[bok]
        empty_b = (~body[biy, bix]) & (bz < dep[biy, bix])
        bix, biy, bk_all, bc_all = bix[empty_b], biy[empty_b], bk_all[empty_b], bc_all[empty_b]
        if len(bix):
            ord_b = np.argsort(bk_all)
            bix, biy, bk_all, bc_all = bix[ord_b], biy[ord_b], bk_all[ord_b], bc_all[ord_b]
            char[biy, bix] = bc_all
            col[biy, bix] = np.maximum(col[biy, bix], BEAM_COL * bk_all[:, None])
            glow_m[biy, bix] |= bk_all > 0.24

        # Rising golden diamond-dust motes floating upward inside the beam
        d = DUST
        dy = Y_SPLIT + ((d[:, 1] + t * (0.14 + 0.14 * d[:, 2])) % 1.15)
        u_d = (dy - Y_SPLIT) / 1.15
        spread = 0.34 + 0.52 * u_d
        ang_d = d[:, 0] * TAU + t * (0.35 + 0.30 * d[:, 3])
        rad_d = spread * np.sqrt(d[:, 4])
        dp = np.stack([rad_d * np.cos(ang_d), dy, rad_d * np.sin(ang_d) + RING_LOCAL_Z], 1).astype(np.float32) @ R_box.T
        dx, dy_s, dz = proj(dp)
        dix, diy = dx.astype(int), dy_s.astype(int)
        dok = (dix >= 0) & (dix < cols) & (diy >= 0) & (diy < rows) & (dz > 0.2)
        dix, diy, dz, ud, ds = dix[dok], diy[dok], dz[dok], u_d[dok], d[dok, 2]
        vis_d = dz < dep[diy, dix] - 0.02
        dix, diy, ud, ds = dix[vis_d], diy[vis_d], ud[vis_d], ds[vis_d]
        if len(dix):
            fade_d = smooth(ud / 0.15) * smooth((1.0 - ud) / 0.25) * beam_strength
            tw_d = 0.55 + 0.45 * np.sin(t * (3.5 + 3.0 * ds) + ud * 14.0)
            k_d = fade_d * tw_d * 1.15
            show_d = k_d > 0.18
            dix, diy, k_d, ds = dix[show_d], diy[show_d], k_d[show_d], ds[show_d]
            char[diy, dix] = np.where(k_d > 0.82, C("*"), np.where(k_d > 0.48, C("+"), C(".")))
            dcol = np.where((ds > 0.65)[:, None], WHITE, GOLD_COL)
            col[diy, dix] = dcol * k_d[:, None]
            glow_m[diy, dix] = True
            steady[diy, dix] = False

    # 5. Clasp Unlock Starburst Flare at front heart tip
    if T_CLASP_FLASH <= t < T_CLASP_FLASH + 0.65:
        fl_c = (1.0 - (t - T_CLASP_FLASH) / 0.65) ** 2
        cl_w = (np.array([0.0, Y_SPLIT - 0.052, Z_TIP + 0.02], np.float32) @ R_box.T)[None]
        cx_s, cy_s, _ = proj(cl_w)
        draw_prism_flare(
            char, col, glow_m, steady, int(cy_s[0]), int(cx_s[0]),
            2 + int(5 * fl_c), GOLD_COL + (WHITE - GOLD_COL) * fl_c, 1.35 * fl_c,
        )

    # 6. 4-Point Spectral Prism Flares firing off spinning diamond crown facets
    if q_open > 0.22:
        macro_boost = 1.0 + 0.65 * span(t, T_MACRO_IN) * (1.0 - span(t, T_MACRO_OUT))
        candidates = []
        for idx_a, (apos, anrm, pcol_idx) in enumerate(FLARE_ANCHORS):
            wn = anrm @ R_ring.T
            if float(wn @ view) < 0.05:
                continue
            spec = max(float(wn @ half_k), float(wn @ half_s) * 0.95, float(wn @ half_f) * 0.90)
            glint = (max(0.0, spec) ** 14) * (0.75 + 0.25 * math.sin(t * 7.0 + idx_a * 2.1))
            if glint > 0.34:
                wp = apos @ R_ring.T + ring_offset
                candidates.append((glint, wp, pcol_idx))

        candidates.sort(key=lambda item: -item[0])
        for glint, wp, pcol_idx in candidates[:4]:
            fx, fy, fz = proj(wp[None])
            ix_f, iy_f = int(fx[0]), int(fy[0])
            if 0 <= ix_f < cols and 0 <= iy_f < rows and fz[0] <= dep[iy_f, ix_f] + 0.08:
                reach = int(np.clip((2.0 + 4.5 * glint) * macro_boost, 2, 8))
                pcol = PRISM_COLS[pcol_idx]
                draw_prism_flare(char, col, glow_m, steady, iy_f, ix_f, reach, pcol, min(1.35, 0.75 + 0.75 * glint))

    loop_fade = float(smooth((LOOP - t) / 0.65))
    if loop_fade < 0.999:
        col *= loop_fade

    return char, col, glow_m, steady


# Window & crisp selective-bloom ASCII renderer
TITLE = "3D Heart Velvet Ring Box & Diamond"
CW, CH, FONT_PX = 6, 9, 10
COLS, ROWS = 136, 118
W, H = COLS * CW, ROWS * CH
MONO = "consolas,menlo,dejavusansmono,couriernew,monospace"
TRAIL = 0.36


class Renderer:
    def __init__(self, cols=COLS, rows=ROWS, cw=CW, ch=CH, font_px=FONT_PX):
        self.cols, self.rows, self.cw, self.ch = cols, rows, cw, ch
        self.w, self.h = cols * cw, rows * ch
        font = pygame.font.SysFont(MONO, font_px, bold=True)
        atlas = []
        for code in range(32, 127):
            s = pygame.Surface((cw, ch))
            g = font.render(chr(code), True, (255, 255, 255))
            s.blit(g, ((cw - g.get_width()) // 2, (ch - g.get_height()) // 2))
            atlas.append(pygame.surfarray.array3d(s).transpose(1, 0, 2))
        self.atlas = np.stack(atlas)

        self.art = pygame.Surface((self.w, self.h))
        self.trail = pygame.Surface((self.w, self.h))
        self.out = pygame.Surface((self.w, self.h))
        self.tint = pygame.Surface((cols, rows))
        self.moving = pygame.Surface((self.w, self.h))
        self.still = pygame.Surface((self.w, self.h))
        self.glow_src = pygame.Surface((self.w, self.h))
        self.backdrop = self._make_backdrop()
        self.last_t = None

    def _make_backdrop(self):
        xs = np.linspace(-1.0, 1.0, self.w)[:, None]
        ys = np.linspace(-1.0, 1.0, self.h)[None, :]
        aura = np.exp(-(xs * xs + (ys + 0.06) ** 2) / 0.68)
        arr = np.empty((self.w, self.h, 3), np.uint8)
        arr[:, :, 0] = np.clip(6 + 13 * aura, 0, 255)
        arr[:, :, 1] = np.clip(5 + 8 * aura, 0, 255)
        arr[:, :, 2] = np.clip(14 + 22 * aura, 0, 255)
        return pygame.surfarray.make_surface(arr)

    @staticmethod
    def blur(src, size, radius):
        small = pygame.transform.smoothscale(src, size)
        if hasattr(pygame.transform, "gaussian_blur"):
            small = pygame.transform.gaussian_blur(small, max(1, radius))
        return small

    def selective_glow(self, col, glow_m):
        if not glow_m.any():
            return
        w, h = self.w, self.h
        self.tinted(col * glow_m[..., None], self.glow_src)
        tight = self.blur(self.glow_src, (w // 5, h // 5), 1)
        wide = self.blur(tight, (w // 10, h // 10), 2)
        for layer, amount in ((tight, 0.72), (wide, 0.42)):
            layer = pygame.transform.smoothscale(layer, (w, h))
            layer.fill((int(255 * amount),) * 3, special_flags=pygame.BLEND_MULT)
            self.out.blit(layer, (0, 0), special_flags=pygame.BLEND_ADD)

    def tinted(self, col, into):
        pygame.surfarray.blit_array(self.tint, (np.clip(col, 0.0, 1.0) * 255).astype(np.uint8).transpose(1, 0, 2))
        pygame.transform.scale(self.tint, (self.w, self.h), into)
        into.blit(self.art, (0, 0), special_flags=pygame.BLEND_MULT)
        return into

    def draw(self, t, auto_cam, extra_yaw, extra_pitch, extra_dist):
        w, h = self.w, self.h
        char, col, glow_m, steady = frame(
            t, auto_cam, extra_yaw, extra_pitch, extra_dist, self.cols, self.rows, self.cw, self.ch
        )
        pygame.surfarray.blit_array(self.art, self.atlas[char].transpose(1, 3, 0, 2, 4).reshape(w, h, 3))

        if self.last_t is None or t < self.last_t:
            self.trail.fill((0, 0, 0))
        self.last_t = t

        self.trail.fill((int(TRAIL * 255),) * 3, special_flags=pygame.BLEND_MULT)
        self.trail.blit(self.tinted(col * (~steady)[..., None], self.moving), (0, 0), special_flags=pygame.BLEND_MAX)

        self.out.blit(self.backdrop, (0, 0))
        self.out.blit(self.trail, (0, 0), special_flags=pygame.BLEND_ADD)
        self.out.blit(self.tinted(col * steady[..., None], self.still), (0, 0), special_flags=pygame.BLEND_MAX)
        self.selective_glow(col, glow_m)
        return self.out


def window_size():
    info = pygame.display.Info()
    k = 1.0
    if info.current_w > 0 and info.current_h > 0:
        k = min(1.0, 0.88 * info.current_h / H, 0.95 * info.current_w / W)
    return int(W * k), int(H * k)


def main():
    pygame.init()
    size = window_size()
    window = pygame.display.set_mode(size)
    pygame.display.set_caption(TITLE)
    renderer, clock = Renderer(), pygame.time.Clock()

    t, paused, auto_cam = 0.0, False, True
    extra_yaw, extra_pitch, extra_dist = 0.0, 0.0, 0.0
    screen = renderer.draw(t, auto_cam, extra_yaw, extra_pitch, extra_dist)

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return 0
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    t, extra_yaw, extra_pitch, extra_dist = 0.0, 0.0, 0.0, 0.0
                elif e.key == pygame.K_c:
                    auto_cam = not auto_cam
                elif e.key == pygame.K_s:
                    pygame.image.save(screen, str(Path(__file__).with_name(f"heart_ring_box_{int(time.time())}.png")))

        dt = clock.tick(30) / 1000.0
        keys = pygame.key.get_pressed()
        extra_yaw += (int(keys[pygame.K_RIGHT]) - int(keys[pygame.K_LEFT])) * dt * 1.1
        extra_pitch += (int(keys[pygame.K_UP]) - int(keys[pygame.K_DOWN])) * dt * 0.7
        if keys[pygame.K_EQUALS] or keys[pygame.K_KP_PLUS]:
            extra_dist -= dt * 1.3
        if keys[pygame.K_MINUS] or keys[pygame.K_KP_MINUS]:
            extra_dist += dt * 1.3

        if not paused:
            t += min(dt, 1.0 / 15.0)
            if t > LOOP:
                t = 0.0
            screen = renderer.draw(t, auto_cam, extra_yaw, extra_pitch, extra_dist)

        window.blit(screen if size == (W, H) else pygame.transform.smoothscale(screen, size), (0, 0))
        pygame.display.flip()


if __name__ == "__main__":
    sys.exit(main())