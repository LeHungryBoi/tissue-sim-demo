"""Render a camera-distance false-colour "depth perception" image from a Blender viewport dump.

Input : .playwright-cli/blender/depth_scene.json (tools/blender/dump_depth_scene.py)
Output: PNG with the depth map below and a separate legend strip added above (never overlaying
        the image), so it can be compared against viewport shading captures.

Usage:
  python tools/blender/depth_perception.py --scene .playwright-cli/blender/depth_scene.json \
      --out .playwright-cli/blender/depth_view.png --colormap thermal --supersample 2
"""
import argparse
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORMAPS = {
    # multi-hue prism ramp (default): near cream -> yellow -> green -> teal -> blue ->
    # violet -> magenta -> red -> dark red far. Many distinct hues across the body depth.
    'spectrum': [
        (0.00, (255, 247, 212)),
        (0.07, (255, 229, 92)),
        (0.14, (197, 236, 84)),
        (0.21, (108, 224, 120)),
        (0.28, (48, 214, 180)),
        (0.35, (40, 196, 236)),
        (0.43, (52, 150, 245)),
        (0.51, (78, 104, 232)),
        (0.59, (124, 84, 224)),
        (0.67, (176, 76, 214)),
        (0.75, (222, 74, 182)),
        (0.82, (245, 72, 124)),
        (0.89, (246, 78, 66)),
        (0.95, (214, 52, 44)),
        (1.00, (150, 24, 30)),
    ],
    # near = bright warm, far = deep cool (monotonic luminance)
    'thermal': [
        (0.00, (255, 246, 190)),
        (0.14, (254, 211, 112)),
        (0.30, (253, 160, 68)),
        (0.46, (240, 96, 72)),
        (0.62, (197, 60, 118)),
        (0.78, (120, 55, 150)),
        (0.90, (60, 64, 150)),
        (1.00, (26, 38, 92)),
    ],
    # classic jet/rainbow near red -> ... -> deep blue far
    'turbo': [
        (0.00, (255, 86, 66)),
        (0.12, (255, 140, 50)),
        (0.24, (255, 200, 60)),
        (0.36, (248, 238, 80)),
        (0.48, (130, 220, 90)),
        (0.60, (40, 195, 170)),
        (0.72, (40, 170, 235)),
        (0.84, (70, 110, 235)),
        (0.93, (105, 65, 190)),
        (1.00, (55, 35, 115)),
    ],
    'viridis': [
        (0.00, (253, 231, 37)),
        (0.25, (122, 209, 81)),
        (0.50, (34, 168, 132)),
        (0.75, (42, 108, 143)),
        (1.00, (68, 1, 84)),
    ],
    # viridis with the near-end yellow swapped for red (blind test variant)
    'redviridis': [
        (0.00, (255, 72, 64)),
        (0.25, (122, 209, 81)),
        (0.50, (34, 168, 132)),
        (0.75, (42, 108, 143)),
        (1.00, (68, 1, 84)),
    ],
    # redviridis with the dull teal/slate mid-band swapped for vivid cyan/electric blue
    'redvivid': [
        (0.00, (255, 70, 62)),
        (0.24, (118, 222, 88)),
        (0.48, (0, 205, 255)),
        (0.72, (58, 92, 255)),
        (1.00, (132, 24, 178)),
    ],
    'coolwarm': [
        (0.00, (255, 214, 96)),
        (0.22, (248, 134, 74)),
        (0.42, (236, 92, 84)),
        (0.50, (242, 238, 224)),
        (0.62, (138, 196, 236)),
        (0.80, (64, 116, 212)),
        (1.00, (26, 46, 124)),
    ],
    'gray': [
        (0.00, (255, 255, 255)),
        (0.50, (160, 160, 166)),
        (1.00, (72, 74, 82)),
    ],
}

# Hard-band palettes: each color covers an equal slice of the legend range.
QUANT_BANDS = {
    'bands8': [
        (255, 229, 92),   # yellow
        (180, 234, 84),   # lime
        (60, 220, 150),   # teal-green
        (40, 196, 236),   # cyan
        (52, 150, 245),   # blue
        (124, 84, 224),   # violet
        (222, 74, 182),   # magenta
        (200, 45, 52),    # red
    ],
}


def make_lut(name, n=1024):
    if name in QUANT_BANDS:
        cols = np.array(QUANT_BANDS[name], dtype=np.uint8)
        k = len(cols)
        return cols[np.minimum(k - 1, (np.arange(n) * k) // n)]
    stops = COLORMAPS[name]
    xs = np.array([s[0] for s in stops])
    cs = np.array([s[1] for s in stops], dtype=float)
    t = np.linspace(0.0, 1.0, n)
    out = np.stack([np.interp(t, xs, cs[:, k]) for k in range(3)], axis=-1)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def nice_range(dmin, dmax):
    span = max(1e-4, dmax - dmin)
    raw = span / 6.0
    steps = [0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0]
    step = min(steps, key=lambda s: abs(s - raw))
    lo = math.floor(dmin / step) * step
    hi = math.ceil(dmax / step) * step
    if hi - lo < step * 1.5:
        hi = lo + step * 2
    return lo, hi, step


def load_font(size, bold=False):
    candidates = [
        r'C:/Windows/Fonts/segoeuib.ttf' if bold else r'C:/Windows/Fonts/segoeui.ttf',
        r'C:/Windows/Fonts/arialbd.ttf' if bold else r'C:/Windows/Fonts/arial.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    ]
    for c in candidates:
        if os.path.exists(c):
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def render_depth(scene, ss=2):
    W0, H0 = scene['viewport']['width'], scene['viewport']['height']
    W, H = W0 * ss, H0 * ss
    V = np.array(scene['view_matrix'], dtype=np.float64)  # world -> view
    R, t = V[:3, :3], V[:3, 3]
    verts = np.array(scene['verts'], dtype=np.float64).reshape(-1, 3)
    tris = np.array(scene['tris'], dtype=np.int64).reshape(-1, 3)
    # Camera-space vertices (camera at origin looking -Z)
    vv = verts @ R.T + t
    zv = -vv[:, 2]
    ok = zv > 1e-3
    lens = scene.get('lens_mm', 50.0)
    sensor = scene.get('sensor_width_mm', 36.0)
    # Blender's 3D viewport maps the 36 mm sensor height to the viewport height.
    f_px = lens / sensor * H
    cx, cy = W * 0.5, H * 0.5

    with np.errstate(divide='ignore', invalid='ignore'):
        sx = f_px * vv[:, 0] / zv + cx
        sy = cy - f_px * vv[:, 1] / zv
    rad = np.linalg.norm(vv, axis=1)

    t = tris
    valid = ok[t[:, 0]] & ok[t[:, 1]] & ok[t[:, 2]]
    t = t[valid]
    x0, y0 = sx[t[:, 0]], sy[t[:, 0]]
    x1, y1 = sx[t[:, 1]], sy[t[:, 1]]
    x2, y2 = sx[t[:, 2]], sy[t[:, 2]]
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    good = np.abs(area) > 1e-9
    t, x0, y0, x1, y1, x2, y2, area = t[good], x0[good], y0[good], x1[good], y1[good], x2[good], y2[good], area[good]

    zbuf = np.full((H, W), np.inf, dtype=np.float32)
    dbuf = np.full((H, W), np.nan, dtype=np.float32)

    order = np.argsort(np.maximum(np.maximum(-vv[t[:, 0], 2], -vv[t[:, 1], 2]), -vv[t[:, 2], 2]))
    inv_area = 1.0 / area
    for idx in order:
        a, b, c = t[idx]
        ax, ay, bx, by, cx_, cy_ = x0[idx], y0[idx], x1[idx], y1[idx], x2[idx], y2[idx]
        minx = max(0, int(math.floor(min(ax, bx, cx_))))
        maxx = min(W - 1, int(math.ceil(max(ax, bx, cx_))))
        miny = max(0, int(math.floor(min(ay, by, cy_))))
        maxy = min(H - 1, int(math.ceil(max(ay, by, cy_))))
        if minx > maxx or miny > maxy:
            continue
        gx = np.arange(minx, maxx + 1, dtype=np.float64)[None, :] + 0.5
        gy = np.arange(miny, maxy + 1, dtype=np.float64)[:, None] + 0.5
        w0 = ((bx - gx) * (cy_ - gy) - (by - gy) * (cx_ - gx)) * inv_area[idx]
        w1 = ((cx_ - gx) * (ay - gy) - (cy_ - gy) * (ax - gx)) * inv_area[idx]
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        za, zb, zc = zv[a], zv[b], zv[c]
        invz = w0 / za + w1 / zb + w2 / zc
        zhit = 1.0 / invz
        sub = zbuf[miny:maxy + 1, minx:maxx + 1]
        mask = inside & (zhit < sub)
        if not mask.any():
            continue
        # perspective-correct camera-space position -> radial distance
        k = mask
        invz_k = invz[k]
        px = (w0[k] / za) * vv[a, 0] + (w1[k] / zb) * vv[b, 0] + (w2[k] / zc) * vv[c, 0]
        py = (w0[k] / za) * vv[a, 1] + (w1[k] / zb) * vv[b, 1] + (w2[k] / zc) * vv[c, 1]
        pz = (w0[k] / za) * vv[a, 2] + (w1[k] / zb) * vv[b, 2] + (w2[k] / zc) * vv[c, 2]
        rd = np.sqrt(px * px + py * py + pz * pz) / invz_k
        sub[k] = zhit[k]
        dbuf[miny:maxy + 1, minx:maxx + 1][k] = rd
    return dbuf, W0, H0


def compose(scene, dbuf, colormap, title, subtitle, bg=(24, 26, 31), ss=2, contour_step=0.0):
    H, W = dbuf.shape
    covered = np.isfinite(dbuf)
    samples = dbuf[covered]
    lo_p, hi_p = np.percentile(samples, [0.3, 99.7])
    lo, hi, step = nice_range(lo_p, hi_p)
    lut = make_lut(colormap)
    t = np.clip((dbuf - lo) / (hi - lo), 0.0, 1.0)
    idx = np.nan_to_num(t, nan=0.0)
    idx = np.round(idx * (len(lut) - 1)).astype(np.int32)
    rgb = lut[idx].astype(float)
    rgb[~covered] = bg
    if contour_step > 0:
        bi = np.floor(dbuf / contour_step)
        edge = np.zeros_like(covered)
        edge[:, :-1] |= covered[:, :-1] & covered[:, 1:] & (bi[:, :-1] != bi[:, 1:])
        edge[:-1, :] |= covered[:-1, :] & covered[1:, :] & (bi[:-1, :] != bi[1:, :])
        rgb[edge] = rgb[edge] * 0.28 + np.array([10, 12, 16]) * 0.72
    # downsample supersampled RGB
    if ss > 1:
        rgb = rgb.reshape(H // ss, ss, W // ss, ss, 3).mean(axis=(1, 3))
    img = Image.fromarray(np.clip(np.round(rgb), 0, 255).astype(np.uint8), 'RGB')
    W0, H0 = img.size

    # --- top legend strip (added above the image, never overlaid) ---
    strip_h = 126
    pad_x = max(28, int(W0 * 0.032))
    canvas = Image.new('RGB', (W0, H0 + strip_h), (18, 20, 24))
    canvas.paste(img, (0, strip_h))
    d = ImageDraw.Draw(canvas)
    f_title = load_font(20, bold=True)
    f_sub = load_font(13)
    f_tick = load_font(12)
    f_small = load_font(11, bold=True)

    d.text((pad_x, 11), title, fill=(236, 238, 242), font=f_title)
    d.text((pad_x, 38), subtitle, fill=(154, 160, 172), font=f_sub)

    bar_x0 = pad_x
    bar_x1 = W0 - pad_x
    bar_y0 = 76
    bar_h = 16
    grad = np.linspace(0, len(lut) - 1, max(1, bar_x1 - bar_x0)).astype(np.int32)
    bar = lut[grad][None, :, :].repeat(bar_h, axis=0)
    canvas.paste(Image.fromarray(bar.astype(np.uint8), 'RGB'), (bar_x0, bar_y0))
    d.rectangle([bar_x0 - 1, bar_y0 - 1, bar_x1, bar_y0 + bar_h], outline=(70, 76, 88))

    d.text((bar_x0, bar_y0 - 18), 'NEAR', fill=(255, 220, 150), font=f_small)
    far_label = 'FAR'
    tw = d.textlength(far_label, font=f_small)
    d.text((bar_x1 - tw, bar_y0 - 18), far_label, fill=(170, 195, 255), font=f_small)

    n_ticks = int(round((hi - lo) / step))
    for k in range(n_ticks + 1):
        v = lo + k * step
        frac = (v - lo) / (hi - lo)
        x = bar_x0 + frac * (bar_x1 - bar_x0)
        d.line([(x, bar_y0 + bar_h), (x, bar_y0 + bar_h + 4)], fill=(120, 126, 138), width=1)
        label = f'{v:.2f} m' if step < 0.1 else f'{v:.1f} m'
        tw = d.textlength(label, font=f_tick)
        tx = min(max(bar_x0, x - tw / 2), bar_x1 - tw)
        d.text((tx, bar_y0 + bar_h + 5), label, fill=(196, 201, 212), font=f_tick)
    return canvas, (lo, hi, step, float(samples.min()), float(samples.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', default='.playwright-cli/blender/depth_scene.json')
    ap.add_argument('--out', default='.playwright-cli/blender/depth_perception.png')
    ap.add_argument('--colormap', default='redvivid', choices=sorted(set(COLORMAPS) | set(QUANT_BANDS)))
    ap.add_argument('--contours', type=float, default=0.0, help='isolines every N metres (e.g. 0.05)')
    ap.add_argument('--title', default='Depth perception view')
    ap.add_argument('--subtitle', default='')
    ap.add_argument('--supersample', type=int, default=2)
    args = ap.parse_args()
    scene = json.load(open(args.scene, encoding='utf8'))
    dbuf, _, _ = render_depth(scene, ss=args.supersample)
    sub = args.subtitle
    if not sub:
        names = ', '.join(o['name'] for o in scene.get('objects', []))
        sub = f'{names}  ·  perspective  ·  colour = Euclidean distance from camera'
    canvas, info = compose(scene, dbuf, args.colormap, args.title, sub, ss=args.supersample, contour_step=args.contours)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    canvas.save(args.out)
    print(f'wrote {args.out} {canvas.size} legend={info[0]:.2f}..{info[1]:.2f}m step={info[2]} data={info[3]:.3f}..{info[4]:.3f}m')


if __name__ == '__main__':
    main()
