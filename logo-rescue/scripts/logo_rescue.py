#!/usr/bin/env python3
"""logo_rescue: raster logo (JPEG / screenshot) -> clean SVG, PDF, transparent PNG, colour guide.

Contours are taken at sub-pixel precision from the anti-aliased edge, then re-fitted
with straight lines, circles and Bezier curves instead of tracing the pixel staircase.
"""
import argparse, json, os, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage import measure

UP = 8  # working upscale


# ---------- colour helpers ----------
def hex2rgb(s):
    s = s.strip().lstrip('#')
    if len(s) != 6:
        sys.exit(f'Bad colour "{s}": use #RRGGBB')
    return np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)], float)

def rgb2hex(c):
    return '#%02X%02X%02X' % tuple(int(round(float(np.clip(x, 0, 255)))) for x in c)

def lab(rgb):
    a = np.asarray(rgb, np.float32) / 255
    return cv2.cvtColor(a.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(a.shape)

def lum(c):
    c = np.asarray(c, float) / 255
    c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    return float(c @ [.2126, .7152, .0722])

def contrast(a, b):
    x, y = sorted((lum(a), lum(b)), reverse=True)
    return (x + .05) / (y + .05)

def cmyk(c):
    c = np.asarray(c, float) / 255
    k = 1 - c.max()
    if k > .999:
        return [0, 0, 0, 100]
    return [int(round(100 * v)) for v in ((1 - c - k) / (1 - k))] + [int(round(100 * k))]


# ---------- input ----------
def load(path, a):
    im = Image.open(path)
    alpha_note = None
    if im.mode in ('RGBA', 'LA', 'P'):
        im = im.convert('RGBA')
        al = np.array(im)[..., 3]
        if al.min() < 250:
            alpha_note = 'source already has transparency'
            vis = np.array(im)[al > 200][:, :3]
            back = 'black' if len(vis) and np.median(vis.mean(1)) > 170 else 'white'
            bg = Image.new('RGBA', im.size, back)
            bg.alpha_composite(im)
            im = bg
    img = np.array(im.convert('RGB'))
    if a.crop:
        x, y, w, h = [int(v) for v in a.crop.split(',')]
        img = img[max(y, 0):y + h, max(x, 0):x + w].copy()
    if img.size == 0:
        sys.exit('Crop is empty')
    s = max(img.shape[:2])
    if s > 1400 and not a.crop:                        # phone screenshot: zoom in first, shrink later
        k = 1000 / s
        small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        fg = foreground(small, hex2rgb(a.bg) if a.bg else dominant_bg(small), a)[0]
        ys, xs = np.where(fg)
        if len(xs) > 20:
            m = .12 * max(np.ptp(xs), np.ptp(ys)) + 6
            x0, x1 = max(0, int((xs.min() - m) / k)), int((xs.max() + m) / k)
            y0, y1 = max(0, int((ys.min() - m) / k)), int((ys.max() + m) / k)
            img = img[y0:y1, x0:x1].copy()
    s = max(img.shape[:2])
    if s > 1400:  # big sources need no more than this
        k = 1400 / s
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return img, alpha_note

def dominant_bg(img):
    q = (img // 8).reshape(-1, 3).astype(int)
    key = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    m = np.bincount(key).argmax()
    px = img.reshape(-1, 3)[key == m]
    c = np.median(px, 0)
    near = np.abs(img.reshape(-1, 3).astype(float) - c).max(1) < 10
    return np.median(img.reshape(-1, 3)[near], 0).astype(float)


# ---------- inks ----------
def tint_of(c, bg, strong):
    """t if colour c lies on the straight mix bg->strong, else None"""
    v = strong - bg
    t = float((c - bg) @ v / (v @ v))
    return t if 0 < t < .9 and np.linalg.norm(c - bg - t * v) < 26 else None

def find_inks(img, fg, bg, max_colors):
    """Flat fills only: edge pixels, glows and JPEG halos must not become brand colours."""
    f = img.astype(np.float32)
    rng = (cv2.dilate(img, np.ones((3, 3))).astype(int) - cv2.erode(img, np.ones((3, 3)))).max(2)
    dist = np.linalg.norm(f - bg, axis=2)
    pool = fg & (rng < 40)
    if pool.sum() < 25:                                # hairline logo: use strongest pixels
        pool = fg & (dist > np.percentile(dist[fg], 75))
    px = f[pool]
    L = lab(px)
    n = len(px)
    left = np.ones(n, bool)
    cands = []
    while left.sum() > max(6, .004 * n) and len(cands) < 24:
        idx = np.flatnonzero(left)
        sub = idx if len(idx) < 1500 else np.random.default_rng(0).choice(idx, 1500, False)
        d = np.linalg.norm(L[sub][:, None] - L[sub][None], axis=2)
        c = L[sub][(d < 5).sum(1).argmax()]
        near = np.linalg.norm(L - c, axis=1)
        core = near < 6
        cands.append((np.median(px[core], 0), int((core & left).sum())))
        left &= near > 13
    cands.sort(key=lambda t: -t[1])
    total = sum(k for _, k in cands)
    inks, dropped = [], []
    for c, k in cands:
        mix = None
        for o, ko in cands:
            if o is c:
                continue
            if k < .3 * ko and np.linalg.norm(lab(np.array([c, o]))[0] - lab(np.array([c, o]))[1]) < 20:
                mix = o                                # JPEG-shifted copy of a bigger colour
                break
            t = tint_of(c, bg, o)
            if t is not None and k < 1.0 * ko:
                mix = o
                break
            for o2, k2 in cands:                       # blend between two other inks
                if o2 is o or o2 is c or k > .25 * min(ko, k2):
                    continue
                t = tint_of(c, o2, o)
                if t is not None and t > .1:
                    mix = o
                    break
            if mix is not None:
                break
        if mix is not None or k < .012 * total:
            dropped.append({'hex': rgb2hex(c), 'share': round(k / total, 3),
                            'reason': 'tint/glow/edge of ' + rgb2hex(mix) if mix is not None else 'too small'})
        else:
            inks.append(c)
    far = max([np.linalg.norm(c - bg) for c in inks], default=0)
    for c in [c for c in inks if np.linalg.norm(c - bg) < .2 * far]:
        dropped.append({'hex': rgb2hex(c), 'reason': 'almost the background colour (glow or JPEG halo)'})
    inks = [c for c in inks if np.linalg.norm(c - bg) >= .2 * far]
    if len(inks) > max_colors:
        dropped += [{'hex': rgb2hex(c), 'reason': 'over max-colors'} for c in inks[max_colors:]]
        inks = inks[:max_colors]
    return inks, dropped


# ---------- curve fitting ----------
def bez(c, t):
    t = np.asarray(t)[:, None]
    return (1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[1] + 3 * (1 - t) * t ** 2 * c[2] + t ** 3 * c[3]

def unit(v):
    n = np.hypot(*v)
    return v / n if n > 1e-9 else np.array([1., 0.])

def fit_one(p, u, t1, t2):
    """least-squares Bezier; a tangent of None (at a corner) is left free"""
    b1, b2 = 3 * (1 - u) ** 2 * u, 3 * (1 - u) * u ** 2
    P0, P3 = p[0], p[-1]
    L = np.hypot(*(P3 - P0))
    r = p - P0 * ((1 - u) ** 3 + b1)[:, None] - P3 * (u ** 3 + b2)[:, None]
    dirs1 = [t1] if t1 is not None else [np.array([1., 0]), np.array([0, 1.])]
    dirs2 = [t2] if t2 is not None else [np.array([1., 0]), np.array([0, 1.])]
    A = np.stack([(b1[:, None] * d).ravel() for d in dirs1] + [(b2[:, None] * d).ravel() for d in dirs2], 1)
    x = np.linalg.lstsq(np.vstack([A, 1e-3 * np.eye(A.shape[1])]), np.r_[r.ravel(), np.zeros(A.shape[1])], rcond=None)[0]
    h1 = sum(v * d for v, d in zip(x[:len(dirs1)], dirs1))
    h2 = sum(v * d for v, d in zip(x[len(dirs1):], dirs2))
    if (t1 is not None and x[0] < 1e-3 * L) or np.hypot(*h1) > 2 * L + 1:
        h1 = (t1 if t1 is not None else unit(P3 - P0)) * L / 3
    if (t2 is not None and x[-1] < 1e-3 * L) or np.hypot(*h2) > 2 * L + 1:
        h2 = (t2 if t2 is not None else unit(P0 - P3)) * L / 3
    return np.array([P0, P0 + h1, P3 + h2, P3])

def fit_curve(p, t1, t2, tol, depth=0):
    if len(p) < 4:
        L = np.hypot(*(p[-1] - p[0])) / 3
        t1 = unit(p[-1] - p[0]) if t1 is None else t1
        t2 = unit(p[0] - p[-1]) if t2 is None else t2
        return [np.array([p[0], p[0] + t1 * L, p[-1] + t2 * L, p[-1]])]
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    u = d / d[-1]
    for _ in range(12):
        c = fit_one(p, u, t1, t2)
        q = bez(c, u)
        e = np.hypot(*(q - p).T)
        if e.max() < tol:
            return [c]
        d1 = 3 * ((1 - u) ** 2)[:, None] * (c[1] - c[0]) + 6 * ((1 - u) * u)[:, None] * (c[2] - c[1]) + 3 * (u ** 2)[:, None] * (c[3] - c[2])
        den = (d1 ** 2).sum(1)
        u = np.clip(u - ((q - p) * d1).sum(1) / np.where(den < 1e-9, 1, den), 0, 1)
        u = np.maximum.accumulate(u)
    if depth > 9:
        return [c]
    m = int(np.clip(e.argmax(), 2, len(p) - 3)) if len(p) > 5 else len(p) // 2
    w = min(14, m, len(p) - 1 - m)
    k = np.arange(-w, w + 1)
    t = -unit(k @ p[m - w:m + w + 1])                  # least-squares tangent, keeps joins smooth
    return fit_curve(p[:m + 1], t1, t, tol, depth + 1) + fit_curve(p[m:], -t, t2, tol, depth + 1)

def line_fit(p):
    c = p.mean(0)
    _, _, v = np.linalg.svd(p - c, full_matrices=False)
    return c, v[0], np.abs((p - c) @ np.array([-v[0][1], v[0][0]])).max()

def resample(p, step):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    n = max(8, int(round(d[-1] / step)))
    s = np.linspace(0, d[-1], n, endpoint=False)
    return np.c_[np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], d[-1] / n

def smooth_run(q, st, sigma=.7, closed=False):
    """remove pixel ripple along the contour, ends stay put"""
    s = sigma / st
    h = int(3 * s)
    if len(q) < 2 * h + 3:
        return q
    k = np.exp(-.5 * (np.arange(-h, h + 1) / s) ** 2)
    k /= k.sum()
    pad = np.r_[q[-h:], q, q[:h]] if closed else np.r_[2 * q[0] - q[h:0:-1], q, 2 * q[-1] - q[-2:-h - 2:-1]]
    return np.c_[np.convolve(pad[:, 0], k, 'valid'), np.convolve(pad[:, 1], k, 'valid')]

def straight_part(q, st, min_len=7.0, dev=.13):
    """longest truly straight horizontal/vertical stretch (letter stems) inside a run.
    The top of a round letter is nearly flat too, so the leftover bow must be tiny."""
    best = None
    for ax in (0, 1):
        v, lo = q[:, ax], 0
        for j in range(len(v)):
            while v[lo:j + 1].max() - v[lo:j + 1].min() > 2 * dev:
                lo += 1
            if (j - lo) * st >= min_len and (best is None or j - lo > best[1] - best[0]):
                best = (lo, j, ax)
    if best is None:
        return None
    i, j, ax = best
    cut = int(.15 * (j - i))
    i, j = (i if i <= 3 else i + cut), (j if j >= len(q) - 4 else j - cut)
    x = np.linspace(-1, 1, j - i + 1)
    a, b, _ = np.polyfit(x, q[i:j + 1, ax], 2)
    L = (j - i) * st
    return (i, j, ax) if L >= .7 * min_len and abs(a) < .05 and abs(b) < .02 * L else None

def fit_run(q, t1, t2, tol, st, stats):
    b = straight_part(q, st)
    if b:
        i, j, ax = b
        trim = int(.8 / st)
        if i > 3:
            i += trim
        else:
            i = 0
        if j < len(q) - 4:
            j -= trim
        else:
            j = len(q) - 1
        c = float(np.median(q[b[0]:b[1] + 1, ax]))
        A, B = q[i].copy(), q[j].copy()
        if i:
            A[ax] = c
        if j < len(q) - 1:
            B[ax] = c
        v = unit(B - A)
        out = []
        if i:
            out += fit_run(np.r_[q[:i], [A]], t1, -v, tol, st, stats)
        stats['lines'] += 1
        out.append(('L', B))
        if j < len(q) - 1:
            out += fit_run(np.r_[[B], q[j + 1:]], v, t2, tol, st, stats)
        return out
    segs = fit_curve(q, t1, t2, tol)
    stats['curves'] += len(segs)
    return [('C', c[1], c[2], c[3]) for c in segs]

def snap_axis(v, lim=2.0):
    a = np.degrees(np.arctan2(v[1], v[0]))
    r = round(a / 90) * 90
    return (np.array([np.cos(np.radians(r)), np.sin(np.radians(r))]) if abs(a - r) < lim else v)

def as_rect(p, stats):
    """hairlines are thinner than the corner window: rebuild them as rectangles"""
    (cx, cy), (w, h), an = cv2.minAreaRect(p.astype(np.float32))
    area = abs((p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum()) / 2
    e1 = np.array([np.cos(np.radians(an)), np.sin(np.radians(an))])
    if w < h:
        w, h, e1 = h, w, np.array([-e1[1], e1[0]])
    e1 = snap_axis(e1, 3.0)
    e2, c, h = np.array([-e1[1], e1[0]]), np.array([cx, cy]), area / max(w, 1e-6)
    q = [c + e1 * w / 2 * i + e2 * h / 2 * j for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    stats['lines'] += 4
    return ('path', q[0], [('L', v) for v in q[1:]])

def fit_loop(pts, tol, stats, bl=1.0):
    """closed contour in source px -> list of ('L', p) / ('C', c1, c2, p), or a circle"""
    p, st = resample(pts, .2)
    n = len(p)
    per = n * st
    A = np.c_[2 * p, np.ones(n)]                       # circle test
    s = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
    r = np.sqrt(max(s[2] + s[0] ** 2 + s[1] ** 2, 1e-9))
    dev = np.abs(np.hypot(*(p - s[:2]).T) - r).max()
    if r > 1.2 and dev < max(tol * 1.3, .012 * r):
        stats['circles'] += 1
        return ('circle', s[0], s[1], r)
    # corners: turn between chords on both sides
    k = max(3, int(round(min(1.7 * bl, per / 14) / st)))
    def turn(k):
        f, b = np.roll(p, -k, 0) - p, p - np.roll(p, k, 0)
        return np.degrees(np.abs(np.arctan2(b[:, 0] * f[:, 1] - b[:, 1] * f[:, 0], (b * f).sum(1))))
    ang = turn(k)
    # a real corner turns at once; a tight curve keeps turning when you look wider
    if 4 * k * st < per / 4:                           # (tiny shapes have no room for the wide look)
        wide = turn(2 * k)
        ang[(ang < 75) & (ang < .69 * wide)] = 0
    else:
        ang[ang < 38] = 0
    corners = []
    for i in np.argsort(-ang):
        if ang[i] < 30:
            break
        if all(min((i - j) % n, (j - i) % n) > k for j in corners):
            corners.append(int(i))
    # Ends of thin strokes (letter E arms): the blur rounds both corners into one bend.
    # Up to ~4 px wide a square and a round end look the same, so take the common one, square.
    if per > 30:
        far_, near_ = int(9 / st), int(4 / st)
        uturn = turn(int(7 / st))
        seen = np.zeros(n, bool)
        for c0 in np.argsort(-uturn):
            if uturn[c0] < 132:
                break
            if seen[c0]:
                continue
            idx = (c0 + np.arange(-far_, far_ + 1)) % n
            seen[idx] = True
            q = p[idx]
            u1, u2 = unit(q[far_ - near_] - q[0]), unit(q[-1] - q[far_ + near_])
            if u1 @ u2 > -.985:
                continue
            ax = unit(u1 - u2)
            tip = far_ - near_ + int((q[far_ - near_:far_ + near_ + 1] @ ax).argmax())
            top = np.flatnonzero(q @ ax > (q @ ax).max() - .12)
            tip = int(round(top.mean()))
            nrm = np.array([-ax[1], ax[0]])
            w = abs((q[far_ - near_] - q[far_ + near_]) @ nrm)
            if not 1.2 < w < 4.4:
                continue
            h = max(2, int(round(w / 2 / st)))
            i, j = int(idx[max(tip - h, 0)]), int(idx[min(tip + h, 2 * far_)])
            keep = int((w / 2 + 1.8) / st)
            c_ = int(idx[min(tip, 2 * far_)])
            near_c = sum(min((k_ - c_) % n, (c_ - k_) % n) <= keep for k_ in corners)
            if near_c >= 2 or (near_c == 1 and .1 < min(abs(ax)) and w > 2.4):
                continue                               # both corners are already there (slanted end)
            corners = [k_ for k_ in corners if min((k_ - c_) % n, (c_ - k_) % n) > keep] + [i, j]
    corners.sort()
    # a blurred spike ends in a blunt 1-2px cap: two corners that are really one tip
    w = int(6 / st)
    if per > 30:
        for a in range(len(corners)):
            i, j = corners[a], corners[(a + 1) % len(corners)]
            L = (j - i) % n
            if 0 < L * st < 3 * bl:
                u1, u2 = unit(p[i] - p[(i - w) % n]), unit(p[(j + w) % n] - p[j])
                if 125 < np.degrees(np.arccos(np.clip(u1 @ u2, -1, 1))) < 166:
                    corners = sorted((set(corners) - {i, j}) | {(i + L // 2) % n})
                    break
    if not corners:
        p = smooth_run(p, st, closed=True)
        p = np.roll(p, -int(p[:, 1].argmin()), 0)      # start at the top extreme
        t = unit(p[8] - p[-8]) if n > 40 else unit(p[2] - p[-2])
        q = np.r_[p, p[:1]]
        return ('path', q[0], fit_run(q, t, -t, tol, st, stats))
    m = len(corners)
    runs = []
    gap = max(1, int(round(1.3 * bl / st)))                 # corners are blurred: ignore them, then rebuild
    for a, i in enumerate(corners):
        j = corners[(a + 1) % m]
        L = (j - i) % n or n
        q = p[(i + np.arange(L + 1)) % n]
        g = min(gap, len(q) // 5)
        q[g:len(q) - g] = smooth_run(q[g:len(q) - g], st)
        runs.append(q)
    lines = []
    for q in runs:
        g = min(gap, len(q) // 4)
        core = q[g:len(q) - g] if len(q) - 2 * g >= 4 else q
        c, v, e = line_fit(core)
        if e < (tol * 1.15 if bl == 1 else np.clip(.025 * len(q) * st, tol * 1.15, .7)) or len(q) * st < 1.2:
            if v @ (q[-1] - q[0]) < 0:
                v = -v
            v = snap_axis(v, 2.0 if len(q) * st > 8 else 5.0)   # short edges are noisier
            lines.append((c, v))
        else:
            lines.append(None)
    def end_line(a, end, far=1):                              # tangent line next to a corner
        if lines[a] is not None:
            return lines[a]
        q = runs[a] if not end else runs[a][::-1]
        g = min(gap * far, len(q) // 5)
        w = q[g:g + max(4, min(int(2.4 * far * bl / st), len(q) // 4))]
        c, v, _ = line_fit(w)
        if v @ (w[-1] - w[0]) * (-1 if end else 1) < 0:   # always point along the contour
            v = -v
        return c, v
    if m <= 2 and all(l is not None for l in lines):
        return as_rect(p, stats)
    verts = []
    for a in range(m):                                 # sharpen corner: intersect both sides
        c0 = runs[a][0]
        (c1, v1), (c2, v2) = end_line(a - 1, True), end_line(a, False)
        if per > 50 and -(v1 @ v2) > .8 and lines[a - 1] is None and lines[a] is None:   # spike: look further from the tip
            (c1, v1), (c2, v2) = end_line(a - 1, True, 2), end_line(a, False, 2)
        den = v1[0] * v2[1] - v1[1] * v2[0]
        x = c0
        if abs(den) > .1:
            d = c2 - c1
            y = c1 + v1 * (d[0] * v2[1] - d[1] * v2[0]) / den
            tip = -(v1 @ v2) > .7                      # spike: its thin end was blurred away
            cap = min(3.0 * bl if tip else 1.7 * bl, max(1.2, per / 25))
            far = np.hypot(*(y - c0))
            if far < cap:
                x = y
            elif tip and (y - c0) @ (v1 - v2) > 0:
                x = c0 + (y - c0) * cap / far
        verts.append(x)
    out = []
    for a, q in enumerate(runs):
        s0, s1 = verts[a], verts[(a + 1) % m]
        if lines[a] is not None:
            out.append(('L', s1))
            stats['lines'] += 1
            continue
        g = min(gap, len(q) // 5)
        g = min(int(g * 1.8), len(q) // 5) if np.hypot(*(s0 - q[0])) > 1.7 or np.hypot(*(s1 - q[-1])) > 1.7 else g
        r_ = np.r_[[s0], q[g:len(q) - g], [s1]]
        out += fit_run(r_, None, None, tol, st, stats)
    return ('path', verts[0], out)

def field_to_path(field, min_area, tol, stats, bl=1.0):
    """field: upscaled coverage 0..1 -> SVG path data in source px"""
    F = np.pad(field, 1)
    d = []
    fm = lambda *v: ' '.join('%.2f' % x for x in v)
    for c in measure.find_contours(F, .5):
        c = (c[:, ::-1] - 1 + .5) / UP
        x, y = c.T
        if abs((x[:-1] * y[1:] - x[1:] * y[:-1]).sum() / 2) < min_area:
            continue
        s = fit_loop(c, tol, stats, bl)
        if s[0] == 'path':                             # a fit that lost its area has collapsed
            P = [np.array([s[1]])]
            for g in s[2]:
                P.append(np.array([g[1]]) if g[0] == 'L' else bez(np.array([P[-1][-1], g[1], g[2], g[3]]), np.linspace(.1, 1, 10)))
            P = np.vstack(P)
            ar = lambda q: abs((q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum()) / 2
            if ar(P) < .6 * ar(c[:-1]):
                s = as_rect(resample(c, .2)[0], stats)
        if s[0] == 'circle':
            _, cx, cy, r = s
            d.append(f'M{fm(cx - r, cy)}A{fm(r, r)} 0 1 0 {fm(cx + r, cy)}A{fm(r, r)} 0 1 0 {fm(cx - r, cy)}Z')
        else:
            t = 'M' + fm(*s[1])
            for g in s[2]:
                t += 'L' + fm(*g[1]) if g[0] == 'L' else 'C' + fm(*g[1], *g[2], *g[3])
            d.append(t + 'Z')
    return ''.join(d)

def up(x):
    return cv2.resize(x.astype(np.float32), None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)


# ---------- main extraction ----------
def foreground(img, bg, a):
    H, W = img.shape[:2]
    notes, gone = [], []
    dE = np.linalg.norm(lab(img) - lab(bg[None])[0], axis=2)
    if (dE < 8).mean() < .25:
        notes.append('background is not flat (photo/gradient): crop tighter or cut the logo out first')
    fg = dE > max(10, .12 * np.percentile(dE, 99.5))
    # screenshot leftovers: bars, dividers and shadows that run into the image border
    n, lb, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if not a.keep_border:
        for i in range(1, n):
            x, y, w, h, s = st[i]
            sides = (x <= 1) + (y <= 1) + (x + w >= W - 1) + (y + h >= H - 1)
            if sides and (sides > 1 or w > .5 * W or h > .5 * H or s < 30):
                fg[lb == i] = False
                gone.append((x, y, x + w, y + h, sides, np.median(img[lb == i], 0)))
            elif sides:
                notes.append('part of the artwork touches the image edge: logo may be cut off')
        # app bars across the whole screen: whatever overlaps them is interface too (player, buttons)
        bars = [(q[1], q[3]) for q in gone if q[2] - q[0] > .9 * W and q[3] - q[1] < .5 * H]
        for i in range(1, n):
            x, y, w, h, s = st[i]
            if any(y < b1 and y + h > b0 for b0, b1 in bars) and w * h < .9 * W * H and fg[lb == i].any():
                fg[lb == i] = False
                gone.append((x, y, x + w, y + h, 2, np.median(img[lb == i], 0)))
        if not fg.any():
            notes = []
        elif gone:
            still = set(np.unique(lb[fg]))
            if not any((st[i][0] <= 1 or st[i][1] <= 1 or st[i][0] + st[i][2] >= W - 1 or st[i][1] + st[i][3] >= H - 1) for i in still):
                notes = [t for t in notes if 'cut off' not in t]
    if gone:
        notes.append(f'removed {len(gone)} screenshot leftover(s) touching the border')
    return fg, notes, gone


# ---------- gradients ----------
class Gradient:
    """linear gradient: colour depends only on the position along one direction"""
    def __init__(self, xy, px):
        c = xy.mean(0)
        A = np.c_[xy - c, np.ones(len(xy))]
        k = np.linalg.lstsq(A, px, rcond=None)[0][:2]              # colour slope in x and y
        u, _, _ = np.linalg.svd(k)
        self.v = u[:, 0] * (1 if u[:, 0].sum() >= 0 else -1)       # left/top to right/bottom
        t = xy @ self.v
        self.t0, self.t1 = np.percentile(t, .5), np.percentile(t, 99.5)
        b = np.clip(((t - self.t0) / max(self.t1 - self.t0, 1e-6) * 24).astype(int), 0, 23)
        have = [i for i in range(24) if (b == i).sum() >= 5]
        self.p = np.array([(i + .5) / 24 for i in have])
        self.c = np.array([np.median(px[b == i], 0) for i in have])
        if len(have) > 4:                                          # light smoothing of the profile
            self.c = np.array([np.average(self.c, axis=0, weights=np.exp(-.5 * ((self.p - q) / .05) ** 2)) for q in self.p])
        self.range = float(np.linalg.norm(np.ptp(self.c, axis=0))) if len(have) else 0
        self.jump = float((np.linalg.norm(np.diff(self.c, axis=0), axis=1) / np.diff(have)).max()) if len(have) > 1 else 0
        self.center = c
        self.error = float(np.median(np.linalg.norm(self.at(xy) - px, axis=1))) if len(have) else 99

    def at(self, xy):
        t = (xy @ self.v - self.t0) / max(self.t1 - self.t0, 1e-6)
        return np.stack([np.interp(t, self.p, self.c[:, i]) for i in range(3)], -1)

    def stops(self, tol=5):
        keep = [0, len(self.p) - 1]                                # fewest stops that follow the profile
        while len(keep) < 7:
            keep.sort()
            e = np.linalg.norm(np.stack([np.interp(self.p, self.p[keep], self.c[keep, i]) for i in range(3)], -1) - self.c, axis=1)
            if e.max() < tol:
                break
            keep.append(int(e.argmax()))
        keep.sort()
        return [(float(self.p[i]), rgb2hex(self.c[i])) for i in keep]

    def svg(self, gid):
        o = self.center - self.v * (self.center @ self.v)
        a, b = o + self.v * self.t0, o + self.v * self.t1
        return ('<linearGradient id="%s" gradientUnits="userSpaceOnUse" x1="%.2f" y1="%.2f" x2="%.2f" y2="%.2f">' % (gid, *a, *b)
                + ''.join('<stop offset="%.3f" stop-color="%s"/>' % q for q in self.stops()) + '</linearGradient>')

    @property
    def mean(self):
        return self.c.mean(0)

def find_gradients(f, fg, bg):
    """-> [(Gradient, mask)], mask of all gradient pixels, colour expected at each of them"""
    H, W = fg.shape
    none = np.zeros((H, W), bool)
    gcol = np.zeros((H, W, 3), np.float32)
    n, lb, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    inner = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    smooth = cv2.GaussianBlur(f, (0, 0), 1)
    def sample(mask):
        y, x = np.where(mask)
        return np.c_[x, y].astype(float) + .5, smooth[y, x].astype(float)
    seeds = []
    for i in range(1, n):
        m = inner & (lb == i)
        if m.sum() < 80:
            continue
        g = Gradient(*sample(m))
        # steady change, not two flat colours side by side
        if g.range > 22 and g.jump < .3 * g.range and g.error < min(10, .3 * g.range):
            seeds.append((i, m, g))
    if not seeds:
        return [], none, gcol
    seeds.sort(key=lambda q: -q[1].sum())
    groups, left = [], seeds
    while left:                                                    # one gradient usually runs across the whole logo
        g0, members, rest = left[0][2], [left[0]], []
        for q in left[1:]:
            both = Gradient(*sample(np.any([m[1] for m in members] + [q[1]], 0)))
            if both.error < 9 and both.jump < .3 * both.range:
                members.append(q)
                g0 = both
            else:
                rest.append(q)
        groups.append([g0, [m[0] for m in members]])
        left = rest
    for g in groups:                                               # grow: neighbours that continue the same gradient
        area = lambda ids: inner & np.isin(lb, ids)
        near_first = sorted((i for i in range(1, n) if (inner & (lb == i)).sum() >= 25),
                            key=lambda i: np.hypot(*(np.array([st[i][0] + st[i][2] / 2, st[i][1] + st[i][3] / 2]) - g[0].center)))
        for _ in range(3):
            taken, before = {i for q in groups for i in q[1]}, len(g[1])
            for i in near_first:
                if i in taken:
                    continue
                xy, px = sample(area([i]))
                both = Gradient(*sample(area(g[1] + [i])))
                own = Gradient(xy, px)                             # flat neighbours must stay flat
                fits = np.median(np.linalg.norm(g[0].at(xy) - px, axis=1)) < 8 and g[0].t0 < np.median(xy @ g[0].v) < g[0].t1
                if not fits and (own.range < 8 or abs(own.v @ g[0].v) < .85):
                    continue
                if both.jump < .22 * both.range and both.error < 9 and np.median(np.linalg.norm(both.at(xy) - px, axis=1)) < 10:
                    g[0] = both
                    g[1].append(i)
            if len(g[1]) == before:
                break
    used = {i for _, ids in groups for i in ids}
    yy, xx = np.mgrid[:H, :W]
    XY = np.stack([xx, yy], -1) + .5
    for i in range(1, n):                                          # thin letters have no solid inside: test them too
        if i in used or st[i][4] < 6:
            continue
        m = lb == i
        d = np.linalg.norm(f[m] - bg, axis=1)
        top = d >= np.percentile(d, 65)
        px, xy = f[m][top], XY[m][top]
        best = None
        for g in groups:
            C = g[0].at(xy) - bg
            t = ((px - bg) * C).sum(1) / (C * C).sum(1)
            off = np.median(np.linalg.norm(px - bg - t[:, None] * C, axis=1))
            if off < 16 and np.median(t) > .4 and (best is None or off < best[0]):
                best = (off, g)
        if best:
            best[1][1].append(i)
    out, allm = [], none.copy()
    for g, ids in groups:
        m = np.isin(lb, ids)
        allm |= m
        gcol[m] = g.at(XY[m])
        out.append((g, m))
    return out, allm, gcol

def extract(img, a):
    H, W = img.shape[:2]
    bg = hex2rgb(a.bg) if a.bg else dominant_bg(img)
    f = img.astype(np.float32)
    fg, notes, gone = foreground(img, bg, a)
    if fg.sum() < 20:
        sys.exit('No logo found: pass --bg, --crop or --keep-border')
    grads, gmask, gcol = find_gradients(f, fg, bg)
    if a.colors:
        gmask[:] = False
        grads = []
    full_fg, fg = fg, fg & ~gmask
    if a.colors:
        inks, dropped = [hex2rgb(c) for c in a.colors.split(',')], []
    else:
        inks, dropped = find_inks(img, fg, bg, a.max_colors) if fg.sum() >= 20 else ([], [])
    if not inks and not grads:
        sys.exit('No flat colours found: pass --colors')
    if not inks:                                       # gradients only: keep the flat branch idle
        fg = np.zeros_like(fg)
        inks = [grads[0][0].mean]
    inks = np.array(inks, float)
    # coverage of each pixel by its best ink
    V = inks - bg
    T = np.stack([((f - bg) @ v) / (v @ v) for v in V], 2)
    R = np.stack([np.linalg.norm(f - bg - np.clip(T[..., i:i + 1], 0, 1) * V[i], axis=2) for i in range(len(inks))], 2)
    solid = fg & (T.max(2) > .35)
    n, lb, st, _ = cv2.connectedComponentsWithStats(solid.astype(np.uint8), connectivity=8)
    near = np.linalg.norm(f[:, :, None] - inks[None, None], axis=3)
    singles = {i: np.zeros((H, W), bool) for i in range(len(inks))}
    multi = np.zeros((H, W), bool)
    comps = 0
    for c in range(1, n):
        if st[c][4] < a.min_area:
            continue
        m = lb == c
        comps += 1
        lab_i = near[m].argmin(1)
        good = near[m].min(1) < 32
        cnt = np.bincount(lab_i[good], minlength=len(inks)).astype(float)
        best = int(R[m].mean(0).argmin()) if cnt.sum() == 0 else int(cnt.argmax())
        # a second ink counts only when the first cannot explain its pixels as a tint
        extra = [i for i in range(len(inks)) if i != best and
                 (good & (lab_i == i) & (R[m][:, best] > 30)).sum() >
                 max(5, .02 * m.sum())]
        if extra:
            multi |= m
        else:
            singles[best] |= m
    k3 = np.ones((3, 3), np.uint8)
    stats = dict(lines=0, curves=0, circles=0)
    tol = a.smooth
    order = sorted(range(len(inks)), key=lambda i: -(singles[i].sum() + (multi & (near.argmin(2) == i)).sum()))
    layers, mono = [], []
    others = lambda i: np.any([singles[j] for j in range(len(inks)) if j != i] + [multi, gmask], 0)
    yy, xx = np.mgrid[:H, :W]
    XY = np.stack([xx, yy], -1) + .5
    glayers, gsolid = [], np.zeros((H, W), bool)
    for g, gm in grads:
        m = cv2.dilate(gm.astype(np.uint8), k3, iterations=2).astype(bool)
        m &= ~(np.any(list(singles.values()) + [multi], 0) | (gmask & ~gm))
        C = np.zeros((H, W, 3), np.float32)
        C[m] = g.at(XY[m]) - bg
        cov = np.clip(((f - bg) * C).sum(2) / np.maximum((C * C).sum(2), 1), 0, 1) * m
        n2, l2, s2, _ = cv2.connectedComponentsWithStats((cov > .35).astype(np.uint8), connectivity=8)
        ok = np.isin(l2, [c for c in range(1, n2) if s2[c][4] >= a.min_area])
        comps += int(sum(s2[c][4] >= a.min_area for c in range(1, n2)))
        gsolid |= ok
        d = field_to_path(cv2.GaussianBlur(up(cov), (0, 0), a.blur * UP), a.min_area, tol, stats)
        glayers.append((g, d))
        mono.append(d)
    for i in order:
        if singles[i].any():
            m = cv2.dilate(singles[i].astype(np.uint8), k3, iterations=2).astype(bool) & ~others(i)
            F = cv2.GaussianBlur(up(np.clip(T[..., i], 0, 1) * m), (0, 0), a.blur * UP)
            d = field_to_path(F, a.min_area, tol, stats)
            layers.append((i, d))
            mono.append(d)
    if multi.any():
        m = cv2.dilate(multi.astype(np.uint8), k3, iterations=2).astype(bool)
        g = cv2.GaussianBlur(f, (0, 0), .6)
        U = np.stack([up(g[..., c]) for c in range(3)], 2)
        cols = np.vstack([inks, bg]).astype(np.float32)
        M8 = cv2.resize(m.astype(np.uint8), None, fx=UP, fy=UP, interpolation=cv2.INTER_NEAREST) > 0
        # A blend of two colours can look like a third one (blue+yellow edge = grey). So each pixel
        # is only compared with the two colours whose solid areas are closest to it.
        e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.6 * UP) | 1,) * 2)
        G = []
        for j in range(len(cols)):
            D = ((U - cols[j]) ** 2).sum(2)
            core = cv2.morphologyEx(((D < 45 ** 2) & M8).astype(np.uint8), cv2.MORPH_OPEN, e) | ((D < 14 ** 2) & M8).astype(np.uint8)
            if j == len(cols) - 1:
                core |= (~M8).astype(np.uint8)
            G.append(cv2.distanceTransform(1 - core, cv2.DIST_L2, 5) if core.any() else np.full(M8.shape, 1e6, np.float32))
        o = np.argsort(np.stack(G), 0)[:2]
        ca, cb = cols[o[0]], cols[o[1]]
        v = ca - cb
        L = np.where(((U - cb) * v).sum(2) > .5 * (v * v).sum(2), o[0], o[1])
        L[~M8] = len(inks)
        area = [(L == i).sum() for i in range(len(inks))]
        soft = lambda M: cv2.GaussianBlur(M.astype(np.float32), (0, 0), max(a.blur, .45) * UP)
        seq = [i for i in np.argsort(area)[::-1] if area[i] > a.min_area * UP * UP]
        for z, i in enumerate(seq):                    # stacked: no hairline gaps between colours
            layers.append((i, field_to_path(soft(np.isin(L, seq[z:])), a.min_area, tol * (1.8 if z else 1), stats, 1.9 if z else 1)))
        # one-colour version: shapes sitting inside another colour are knocked out
        M = L < len(inks)
        for i in seq[1:]:
            nn, l2, s2, _ = cv2.connectedComponentsWithStats((L == i).astype(np.uint8), connectivity=8)
            for c in range(1, nn):
                blob = (l2 == c).astype(np.uint8)
                ring = (cv2.dilate(blob, np.ones((5, 5), np.uint8)) > 0) & (blob == 0)
                touch = (L[ring] < len(inks)).mean()
                if touch > .55:
                    M &= blob == 0
                elif touch > .08:
                    notes.append('one-colour version: two colours touch side by side and merge into one shape, check it')
        mono.append(field_to_path(soft(M), a.min_area, tol * 1.8, stats, 1.9))
    ink_px = solid & np.isin(lb, [c for c in range(1, n) if st[c][4] >= a.min_area])
    flat_px = ink_px
    ink_px = ink_px | gsolid
    ys, xs = np.where(ink_px)
    box = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
    # a removed piece in the logo's own colour, in line with it, is a cut letter and not a page divider
    for gx0, gy0, gx1, gy1, sides, col in gone:
        lh = box[3] - box[1]
        inline = gy0 >= box[1] - .15 * lh and gy1 <= box[3] + .15 * lh and max(gx0 - box[2], box[0] - gx1) < .8 * lh
        if sides == 1 and inline and np.linalg.norm(inks - col, axis=1).min() < 90:
            notes.append('part of the artwork touches the image edge: logo may be cut off')
    solid = solid | gsolid
    glow = full_fg & ~cv2.dilate(solid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if glow.sum() > .15 * ink_px.sum():
        notes.append('soft glow/shadow around the logo was dropped')
    share = [float((flat_px & (near.argmin(2) == i)).sum() / ink_px.sum()) for i in range(len(inks))]
    if grads:                                          # gradients become extra entries after the flat colours
        flat = bool(flat_px.any())
        inks = np.vstack([inks] * flat + [g.mean[None] for g, _ in grads])
        share = (share if flat else []) + [float((gsolid & gm).sum() / ink_px.sum()) for _, gm in grads]
        k0 = len(inks) - len(grads)
        layers = [(k0 + z, d) for z, (_, d) in enumerate(glayers)] + (layers if flat else [])
    fills = [None] * (len(inks) - len(grads)) + [g for g, _ in grads]
    return dict(bg=bg, inks=inks, layers=layers, mono=''.join(mono), box=box, notes=sorted(set(notes)),
                dropped=dropped, stats=stats, comps=comps, share=share, fills=fills, gmask=gmask, gcol=gcol)


# ---------- output ----------
def svg(parts, box, pad, bg=None):
    x0, y0, x1, y1 = box
    vb = (x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad)
    s = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="%g %g %g %g" width="%g" height="%g">' % (*vb, vb[2], vb[3])
    if bg:
        s += '<rect x="%g" y="%g" width="%g" height="%g" fill="%s"/>' % (*vb, bg)
    gr = []
    for col, _ in parts:
        if isinstance(col, Gradient) and col not in gr:
            gr.append(col)
    if gr:
        s += '<defs>' + ''.join(g.svg(f'g{i + 1}') for i, g in enumerate(gr)) + '</defs>'
    for col, d in parts:
        if isinstance(col, Gradient):
            col = f'url(#g{gr.index(col) + 1})'
        if d:
            s += f'<path fill="{col}" fill-rule="evenodd" d="{d}"/>'
    return s + '</svg>\n'

def render(s, **k):
    import cairosvg, io
    return Image.open(io.BytesIO(cairosvg.svg2png(bytestring=s.encode(), **k))).convert('RGBA')

def fit(im, w, h):
    k = min(w / im.width, h / im.height)
    return im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)

# Limits come from a test on 4 logos at 12-64 px letters, JPEG 35-85, with and without blur:
# below them letters visibly lose their shape.
MIN_LETTER, GOOD_LETTER = 26, 34      # effective height of a typical letter/element, px
MAX_NOISE, MAX_UNFLAT, MAX_DRIFT = .06, .12, .3

def assess(img, r, a):
    """measure the source; any reason means the logo must not be delivered"""
    x0, y0, x1, y1 = r['box']
    bg, inks = r['bg'], r['inks']
    g = img[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6].astype(np.float32)
    d = np.linalg.norm(g - bg, axis=2)
    weak = min(np.linalg.norm(c - bg) for c in inks)
    span = max(np.linalg.norm(c - bg) for c in inks)
    for g_ in [q for q in r['fills'] if q]:
        weak = min(weak, np.linalg.norm(g_.c - bg, axis=1).min())
    m = (d > .5 * weak).astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    big = [t for t in st[1:] if t[4] >= 8]
    letter = float(np.median([max(t[2], t[3]) for t in big])) if big else 0
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, scale=.125), cv2.Sobel(g, cv2.CV_32F, 0, 1, scale=.125)
    grad = np.sqrt((gx ** 2 + gy ** 2).sum(2))
    grad = cv2.dilate(grad, np.ones((3, 3)))
    local = cv2.dilate(d, np.ones((7, 7)))
    k3 = np.ones((3, 3), np.uint8)
    edge_px = (m > 0) & (cv2.erode(m, k3) == 0)
    edge = float(np.median(local[edge_px] / np.maximum(grad[edge_px], 1))) if edge_px.any() else 9
    ring = (cv2.dilate(m, np.ones((15, 15), np.uint8)) > 0) & (cv2.dilate(m, np.ones((7, 7), np.uint8)) == 0)
    noise = float(np.sqrt((d[ring] ** 2).mean()) / span) if ring.any() else 0
    inner = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
    near = np.linalg.norm(g[:, :, None] - inks[None, None], axis=3).min(2)
    cut = np.s_[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6]
    gm = r['gmask'][cut]
    near[gm] = np.linalg.norm(g - r['gcol'][cut], axis=2)[gm]
    unflat = float((near[inner] > 34).mean()) if inner.sum() > 30 else 0
    # gradient: inside one shape the colour changes steadily with position and fits no flat ink
    slope_px = 0
    for i in range(1, n):
        yy, xx = np.where(inner & (lb == i))
        if len(yy) < 60:
            continue
        px = g[yy, xx]
        A = np.c_[xx - xx.mean(), yy - yy.mean(), np.ones(len(xx))]
        fitc = A @ np.linalg.lstsq(A, px, rcond=None)[0]
        var = ((px - px.mean(0)) ** 2).sum()
        rng_ = np.linalg.norm(np.percentile(fitc, 98, 0) - np.percentile(fitc, 2, 0))
        if rng_ > 15 and ((px - fitc) ** 2).sum() < .4 * var and np.median(near[yy, xx]) > 4:
            slope_px += len(yy)
    drift = slope_px / max(1, int(inner.sum()))
    # upscaling adds pixels but no detail: a soft edge lowers the real size
    eff = letter * min(1, 2.0 / edge)
    # anything solid in the source that is missing in the redraw
    h, w = img.shape[:2]
    done = np.array(render(svg([('#000', r['mono'])], [0, 0, w, h], 0), output_width=w, output_height=h))[..., 3]
    done = done[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6]
    lost = sum(1 for i in range(1, n) if st[i][4] >= 8 and done[lb == i].mean() < 60)
    R = []
    if eff < MIN_LETTER:
        R.append('blurry' if letter >= MIN_LETTER else 'too_small')
    if noise > MAX_NOISE:
        R.append('jpeg_noise')
    if (unflat > MAX_UNFLAT or drift > MAX_DRIFT) and not R:              # in tiny logos this is only JPEG colour bleed
        R.append('complex_colors')
    if any('not flat' in t for t in r['notes']):
        R.append('busy_background')
    if any('cut off' in t for t in r['notes']):
        R.append('cut_off')
    if span < 60:
        R.append('low_contrast')
    if lost:
        R.append('details_lost')
    if len(inks) >= a.max_colors:
        R.append('too_many_colors')
    v = 'rejected' if R else 'good' if eff >= GOOD_LETTER else 'acceptable'
    return dict(verdict=v, reasons=R, source_px=[w, h], logo_px=[x1 - x0, y1 - y0],
                letter_px=round(letter), effective_letter_px=round(eff), needed_letter_px=MIN_LETTER,
                edge_softness=round(edge, 2), jpeg_noise=round(noise, 3), non_flat=round(unflat, 3), gradient=round(drift, 2), lost_parts=lost)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input')
    ap.add_argument('-o', '--out', required=True)
    ap.add_argument('-n', '--name', default='logo')
    ap.add_argument('--crop', help='x,y,w,h in source px')
    ap.add_argument('--bg', help='background colour #RRGGBB')
    ap.add_argument('--colors', help='exact ink colours: #RRGGBB,#RRGGBB')
    ap.add_argument('--max-colors', type=int, default=6)
    ap.add_argument('--keep-border', action='store_true', help='keep shapes that touch the image edge')
    ap.add_argument('--min-area', type=float, default=3, help='drop specks smaller than this, px')
    ap.add_argument('--smooth', type=float, default=.2, help='curve tolerance in source px: .1 exact .. .5 smooth')
    ap.add_argument('--blur', type=float, default=.35, help='noise suppression in source px: 0 .. 1')
    ap.add_argument('--export', help='final files, only after the user approved the preview: svg,png,pdf')
    ap.add_argument('--versions', default='all', help='for --export: color,white,black,color-on-light,color-on-dark or all')
    ap.add_argument('--png-size', type=int, default=3000, help='long side of PNG')
    a = ap.parse_args()
    import cairosvg
    img, an = load(a.input, a)
    r = extract(img, a)
    if an:
        r['notes'].append(an)
    os.makedirs(a.out, exist_ok=True)
    q = assess(img, r, a)
    if q['verdict'] == 'rejected':                     # no files on purpose: a bad logo must not look finished
        print(json.dumps(dict(quality=q, background=rgb2hex(r['bg']), colors=[rgb2hex(c) for c in r['inks']],
                              notes=r['notes'], files=[]), ensure_ascii=False, indent=1))
        return
    x0, y0, x1, y1 = r['box']
    pad = max(1.0, round(.02 * max(x1 - x0, y1 - y0), 1))
    inks, hexes = r['inks'], [g or rgb2hex(c) for g, c in zip(r['fills'], r['inks'])]
    dark = min(inks, key=lum)
    dark_hex = rgb2hex(dark) if lum(dark) < .03 else '#111111'
    def swapped(on):                                   # neutral inks flip, brand hues stay
        out = []
        for c, g in zip(inks, r['fills']):
            if g:
                out.append(g)
                continue
            L_, A_, B_ = lab(np.array([c]))[0]
            low = contrast(c, on) < 2
            out.append((dark_hex if lum(on) > .5 else '#FFFFFF') if low and np.hypot(A_, B_) < 14 else rgb2hex(c))
        return out
    white, black = np.array([255.] * 3), np.array([17.] * 3)
    var = {'color': [(hexes[i], d) for i, d in r['layers']]}
    for key, on in (('color-on-light', white), ('color-on-dark', black)):
        s = swapped(on)
        if s != hexes and len(set(s)) == len(set(hexes)):
            var[key] = [(s[i], d) for i, d in r['layers']]
    var['black'] = [('#000000', r['mono'])]
    var['white'] = [('#FFFFFF', r['mono'])]
    files = []
    size = {'output_width': a.png_size} if x1 - x0 >= y1 - y0 else {'output_height': a.png_size}
    fmts = [t.strip().lower() for t in (a.export or '').split(',') if t.strip()]
    want = list(var) if a.versions == 'all' else [t.strip() for t in a.versions.split(',')]
    bad = [t for t in fmts if t not in ('svg', 'png', 'pdf')] + [t for t in want if t not in var]
    if bad:
        sys.exit(f'Unknown format or version: {bad}. Versions here: {list(var)}')
    for k, parts in list(var.items()):
        s = svg(parts, r['box'], pad)
        im = var[k] = render(s, **size)
        for t in fmts if k in want else []:
            name = f'{a.name}_{k}.{t}'
            path = os.path.join(a.out, name)
            if t == 'svg':
                open(path, 'w').write(s)
            elif t == 'png':
                im.save(path)
            else:
                cairosvg.svg2pdf(bytestring=s.encode(), write_to=path)
            files.append(name)
    # fidelity: redraw at source size and compare with the source
    h, w = img.shape[:2]
    full = render(svg([(hexes[i], d) for i, d in r['layers']], [0, 0, w, h], 0, rgb2hex(r['bg'])), output_width=w, output_height=h)
    m = int(max(3, pad))
    sl = np.s_[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
    A, B = img[sl].astype(float), np.array(full.convert('RGB'))[sl].astype(float)
    err = np.linalg.norm(A - B, axis=2)
    span = max(np.linalg.norm(c - r['bg']) for c in inks)
    # share of the logo that differs; glow/JPEG noise under 12% of contrast is ignored
    ink = np.linalg.norm(B - r['bg'], axis=2)
    fid = round(100 * (1 - min(1, np.clip(err - .12 * span, 0, None).sum() / max(1, ink.sum()))), 1)
    # check sheet: source | redraw | difference
    z = 1500 / A.shape[1]
    sz = (1500, max(1, round(A.shape[0] * z)))
    big = render(svg([(hexes[i], d) for i, d in r['layers']], [sl[1].start, sl[0].start, sl[1].start + A.shape[1], sl[0].start + A.shape[0]], 0, rgb2hex(r['bg'])), output_width=sz[0], output_height=sz[1]).convert('RGB')
    hm = Image.fromarray((255 - np.clip(err / span * 255, 0, 255)).astype(np.uint8)).resize(sz, 0).convert('RGB')
    sheet = Image.new('RGB', (1500, sz[1] * 3 + 40), '#8A8A8A')
    for i, im in enumerate((Image.fromarray(A.astype(np.uint8)).resize(sz, 0), big, hm)):
        sheet.paste(im, (0, i * (sz[1] + 20)))
    sheet.save(os.path.join(a.out, 'check.png'))
    sheet.crop((0, 0, 1500, sz[1] * 2 + 20)).save(os.path.join(a.out, f'{a.name}_before-after.png'))
    # preview on backgrounds
    acc = rgb2hex(max(inks, key=lambda c: np.hypot(*lab(np.array([c]))[0][1:])))
    acc = acc if .02 < lum(hex2rgb(acc)) < .6 else '#4B5563'
    light, darkv = var.get('color-on-light', var['color']), var.get('color-on-dark', var['color'])
    cells = [('#FFFFFF', light, 'color / light'), ('#111111', darkv, 'color / dark'),
             ('#FFFFFF', var['black'], 'black'), (acc, var['white'], 'white')]
    ch = int(np.clip(620 * light.height / light.width + 130, 260, 640))
    ph = 2 * ch + 170
    pv = Image.new('RGB', (1600, ph), '#F1F1F1')
    dr = ImageDraw.Draw(pv)
    ft = ImageFont.load_default(20)
    for i, (b, im, t) in enumerate(cells):
        x, y = (i % 2) * 800, (i // 2) * ch
        dr.rectangle((x, y, x + 799, y + ch - 1), fill=b)
        th = fit(im, 620, ch - 110)
        pv.paste(th, (x + (800 - th.width) // 2, y + (ch - th.height) // 2), th)
        dr.text((x + 20, y + 14), t, font=ft, fill='#FFFFFF' if lum(hex2rgb(b)) < .4 else '#444444')
    for i, c in enumerate(hexes):
        x = 30 + i * 260
        bx = (x, 2 * ch + 30, x + 70, 2 * ch + 130)
        if isinstance(c, Gradient):
            e0, e1 = c.c[0], c.c[-1]
            for z in range(100):
                q_ = np.array([np.interp(z / 99, c.p, c.c[:, k]) for k in range(3)])
                dr.line((bx[0], bx[1] + z, bx[2], bx[1] + z), fill=rgb2hex(q_))
            dr.text((x + 84, 2 * ch + 34), 'gradient', font=ImageFont.load_default(15), fill='#555555')
            dr.text((x + 84, 2 * ch + 58), rgb2hex(e0), font=ft, fill='#222222')
            dr.text((x + 84, 2 * ch + 92), rgb2hex(e1), font=ft, fill='#222222')
            continue
        dr.rounded_rectangle(bx, 10, fill=c, outline='#BBBBBB')
        dr.text((x + 84, 2 * ch + 44), c, font=ft, fill='#222222')
        dr.text((x + 84, 2 * ch + 78), 'RGB ' + ' '.join(str(int(round(v))) for v in inks[i]), font=ImageFont.load_default(15), fill='#555555')
    pv.save(os.path.join(a.out, f'{a.name}_versions.png'))
    names = [('gradient ' if g else '') + rgb2hex(c) for g, c in zip(r['fills'], inks)]
    for hx, c in zip(names, inks):
        if contrast(c, black) < 2 and 'color-on-dark' not in var:
            r['notes'].append(f'{hx} is hard to see on dark backgrounds: use the white version there')
        if contrast(c, white) < 2 and 'color-on-light' not in var:
            r['notes'].append(f'{hx} is hard to see on white: use the black version there')
    rep = dict(quality=q, background=rgb2hex(r['bg']),
               colors=[dict(**({'gradient': [dict(at=round(o, 2), hex=h_, rgb=[int(v) for v in hex2rgb(h_)], cmyk_approx=cmyk(hex2rgb(h_))) for o, h_ in g.stops()]}
                               if g else dict(hex=rgb2hex(c), rgb=[int(round(v)) for v in c], cmyk_approx=cmyk(c))), share=round(s, 3),
                            contrast_on_white=round(contrast(c, white), 1), contrast_on_black=round(contrast(c, black), 1))
                       for g, c, s in zip(r['fills'], inks, r['share'])],
               ignored_colors=r['dropped'], fidelity_percent=fid, shapes=r['comps'], geometry=r['stats'],
               notes=r['notes'], preview=[f'{a.name}_before-after.png', f'{a.name}_versions.png'], check='check.png', files=files)
    print(json.dumps(rep, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main()
