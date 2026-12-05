#!/usr/bin/env python3
"""Zero-dependency Z-Anatomy metrics and cross-section query helper (stdlib only)."""

import argparse
import json
import math
import pathlib
import struct
import zlib

ANATOMY_ROOT = pathlib.Path(__file__).resolve().parent.parent
METRICS_PATH = ANATOMY_ROOT / "z-anatomy-metrics.json"


def load_metrics():
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def matches_pattern(part_id: str, pattern: str) -> bool:
    lp = part_id.lower()
    pl = pattern.lower()
    if pl == lp or pl in lp:
        return True
    if pl.endswith(".l") or pl.endswith(".r"):
        return lp.endswith(pl[-2:]) and pl[:-2] in lp
    return False


def cmd_search(data, args):
    query = (args.query or "").lower()
    systems = args.system.split(",") if args.system else list(data["structures"].keys())
    hits = []
    for sys_id in systems:
        for item in data["structures"].get(sys_id, []):
            la = (item.get("la") or "").lower()
            if not query or query in item["id"].lower() or query in la:
                hits.append({"system": sys_id, **item})
    print(json.dumps({"count": len(hits), "results": hits[: args.limit]}, indent=2))


def cmd_info(data, args):
    systems = args.system.split(",") if args.system else list(data["structures"].keys())
    hits = []
    for sys_id in systems:
        for item in data["structures"].get(sys_id, []):
            if any(matches_pattern(item["id"], pat) for pat in args.patterns):
                hits.append({"system": sys_id, **item})
    print(json.dumps({"count": len(hits), "items": hits[: args.limit]}, indent=2))


def cmd_slices(data, args):
    systems = args.system.split(",") if args.system else ["skeletal", "muscular"]
    key = "horizontalSlices" if args.full else "torsoSlicesX17cm"
    out = {}
    for sys_id in systems:
        rows = data.get(key, {}).get(sys_id, [])
        if args.y is not None:
            rows = sorted(rows, key=lambda r: abs(r["y"] - args.y))[:3]
        out[sys_id] = rows
    print(json.dumps({"sliceSet": key, "coordinateFrame": data["coordinateFrame"], "slices": out}, indent=2))


def write_png(out_path: str, width: int, height: int, rgb: bytearray):
    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    stride = width * 3 + 1
    raw = bytearray(stride * height)
    for y in range(height):
        raw[y * stride] = 0
        raw[y * stride + 1 : y * stride + 1 + width * 3] = rgb[
            y * width * 3 : (y + 1) * width * 3
        ]
    idat = zlib.compress(bytes(raw), 6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    pathlib.Path(out_path).write_bytes(png)


def cmd_plot_slice(data, args):
    """Render an orthographic X/Z cross-section overlay (skeletal + muscular) at nearest stored Y."""
    y_target = args.y if args.y is not None else 1.245
    use_full = args.full or not (0.89 <= y_target <= 1.36)
    key = "horizontalSlices" if use_full else "torsoSlicesX17cm"
    size = 520
    rgb = bytearray([14, 19, 27] * (size * size))
    cx, cy = size // 2, size // 2
    scale = 950.0  # pixels per meter

    def set_px(px: int, py: int, col):
        if 0 <= px < size and 0 <= py < size:
            off = (py * size + px) * 3
            rgb[off : off + 3] = bytes(col)

    def draw_line(x0, y0, x1, y1, col):
        steps = max(1, int(max(abs(x1 - x0), abs(y1 - y0))))
        for i in range(steps + 1):
            t = i / steps
            set_px(round(x0 + (x1 - x0) * t), round(y0 + (y1 - y0) * t), col)

    # Grid lines
    for i in range(size):
        set_px(cx, i, (32, 42, 56))
        set_px(i, cy, (32, 42, 56))

    colors = {"muscular": (224, 96, 80), "skeletal": (228, 220, 198)}
    chosen = {}
    for sys_id in ("muscular", "skeletal"):
        rows = data.get(key, {}).get(sys_id, [])
        if not rows:
            continue
        sl = min(rows, key=lambda r: abs(r["y"] - y_target))
        chosen[sys_id] = sl["y"]
        rays = sl["rays"]
        n = len(rays)
        pts = []
        for idx, r in enumerate(rays):
            ang = (2 * math.pi * idx) / n
            x = r * math.sin(ang)
            z = r * math.cos(ang)
            pts.append((cx + x * scale, cy - z * scale))
        for idx in range(n):
            p0 = pts[idx]
            p1 = pts[(idx + 1) % n]
            draw_line(p0[0], p0[1], p1[0], p1[1], colors[sys_id])

    write_png(args.out, size, size, rgb)
    print(json.dumps({"out": args.out, "sliceSet": key, "requestedY": y_target, "matchedY": chosen}, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Query pre-extracted Z-Anatomy metrics (Python stdlib only)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_search = sub.add_parser("search")
    p_search.add_argument("query", nargs="?", default="")
    p_search.add_argument("--system", default=None)
    p_search.add_argument("--limit", type=int, default=60)

    p_info = sub.add_parser("info")
    p_info.add_argument("patterns", nargs="+")
    p_info.add_argument("--system", default=None)
    p_info.add_argument("--limit", type=int, default=30)

    p_slices = sub.add_parser("slices")
    p_slices.add_argument("--system", default=None)
    p_slices.add_argument("--y", type=float, default=None)
    p_slices.add_argument("--full", action="store_true")

    p_plot = sub.add_parser("plot-slice")
    p_plot.add_argument("--y", type=float, default=1.245)
    p_plot.add_argument("--full", action="store_true")
    p_plot.add_argument("--out", default="/tmp/z-slice.png")

    args = parser.parse_args()
    data = load_metrics()
    if args.cmd == "search":
        cmd_search(data, args)
    elif args.cmd == "info":
        cmd_info(data, args)
    elif args.cmd == "slices":
        cmd_slices(data, args)
    elif args.cmd == "plot-slice":
        cmd_plot_slice(data, args)


if __name__ == "__main__":
    main()
