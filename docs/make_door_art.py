"""Textured "Blue Door" images for the README and LinkedIn.

    python3 docs/make_door_art.py   -> docs/assets/door/*.jpg (README), linkedin/door/*.png

Every texture is noise generated here with fixed seeds, so the images can be rebuilt exactly.
The numbers come from title_direction.ipynb (AUDIT_REPORT sections TD to TD.3).
Fonts: IBM Plex Sans (system package fonts-ibm-plex).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
K = 2                                              # draw at twice the size, then shrink
FONT = "/usr/share/fonts/truetype/ibm-plex/IBMPlexSans-{}.ttf"
INK, BLUE, DEEP, SKY = (13, 27, 42), (16, 92, 176), (8, 52, 108), (52, 136, 222)
WHITE, PLASTER, SUN, CORAL = (255, 255, 255), (236, 240, 244), (255, 199, 52), (212, 70, 44)
STONE, PALE = (226, 200, 150), (176, 190, 208)
RNG = np.random.default_rng(7)

# 2023-2026: rule A, 140 calls
RIGHT, WRONG, FLAT = 79, 33, 28
PROFILE = [.481, .558, .505, .482, .490, .705, .562, .538, .470, .529, .426, .505, .462, .532, .446, .473]
LANDOR = [("12 Oct", 14.32), ("13", 14.15), ("14", 14.00), ("16", 13.90), ("19", 13.90), ("20", 14.73)]


# ---------- noise and materials ----------
def noise(w, h, cell, octaves=4, stretch=(1, 1)):
    """Value noise in 0..1: coarse random grids, smoothed up and summed."""
    out, amp, total = np.zeros((h, w), np.float32), 1.0, 0.0
    for o in range(octaves):
        c = max(cell / 2 ** o, 1)
        gw, gh = max(int(w / (c * stretch[0])), 2), max(int(h / (c * stretch[1])), 2)
        g = Image.fromarray((RNG.random((gh, gw)) * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        out += np.asarray(g, np.float32) / 255 * amp
        total += amp
        amp *= .55
    return out / total


def img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def solid(w, h, colour):
    return np.ones((h, w, 3), np.float32) * np.array(colour, np.float32)


def plaster(w, h, colour=PLASTER, depth=1.0):
    """Lime-washed wall: lumps lit from the top left, plus pits."""
    bumps = noise(w, h, 90 * K, 5)
    light = (bumps - np.roll(bumps, (4 * K, 4 * K), (0, 1))) * 190 * depth
    pits = (noise(w, h, 3 * K, 2) < .30) * -14 * depth
    broad = (noise(w, h, 420 * K, 2) - .5) * 16
    return img(solid(w, h, colour) + (light + pits + broad)[..., None])


def paint(w, h, colour, strength=1.0, along="y"):
    """Brushed enamel: long streaks, blotches, and flecks where it has worn."""
    st = (1, 22) if along == "y" else (22, 1)
    streak = (noise(w, h, 5 * K, 3, st) - .5) * 46 * strength
    blot = (noise(w, h, 160 * K, 3) - .5) * 40 * strength
    a = solid(w, h, colour) + (streak + blot)[..., None]
    wear = (noise(w, h, 26 * K, 4) > .70) & (noise(w, h, 4 * K, 2) > .60)
    mix = .45 * min(strength, 1)
    a[wear] = a[wear] * (1 - mix) + np.array((190, 215, 240), np.float32) * mix
    return img(a)


def wood_door(w, h, planks=8):
    """Painted planks: grain that bends, dark seams with a lit edge."""
    x = np.arange(w, dtype=np.float32)[None, :].repeat(h, 0)
    warp = noise(w, h, 130 * K, 3, (1, 4)) * 34 * K + noise(w, h, 20 * K, 2, (1, 5)) * 5 * K
    a = np.asarray(paint(w, h, BLUE), np.float32).copy()
    grain = np.sin((x + warp) / (3.2 * K)) * 7 + (noise(w, h, 2 * K, 2, (1, 30)) - .5) * 30
    a += grain[..., None]
    pw = w / planks
    for i in range(planks):
        a[:, int(i * pw):int((i + 1) * pw)] *= RNG.uniform(.90, 1.08)
    for i in range(1, planks):
        s = int(i * pw)
        a[:, s - 2 * K:s + K] *= .42
        a[:, s + K:s + 3 * K] = a[:, s + K:s + 3 * K] * .6 + np.array((120, 176, 235), np.float32) * .4
    return img(a)


def stud(layer, x, y, r, metal=(34, 40, 52)):
    """A hand-hammered nail head: shadow, lumpy dome, highlight."""
    x, y, r = x + RNG.uniform(-1.2, 1.2) * K, y + RNG.uniform(-1.2, 1.2) * K, r * RNG.uniform(.9, 1.1)
    n = int(r * 3.4)
    yy, xx = np.mgrid[-n // 2:n // 2, -n // 2:n // 2].astype(np.float32)
    ang = np.arctan2(yy, xx)
    wob = 1 + .05 * np.sin(ang * 5 + RNG.uniform(0, 6)) + .03 * np.sin(ang * 9 + RNG.uniform(0, 6))
    d = np.hypot(xx, yy) / (r * wob)
    sh = np.zeros((*d.shape, 4), np.uint8)
    sh[..., 3] = (np.clip(1.25 - np.hypot(xx - r * .38, yy - r * .55) / r, 0, 1) * 190).astype(np.uint8)
    pos = (int(x - n / 2), int(y - n / 2))
    layer.alpha_composite(Image.fromarray(sh).filter(ImageFilter.GaussianBlur(K)), pos)
    z = np.sqrt(np.clip(1 - d ** 2, 0, 1))
    lam = np.clip((-xx / r * .55 - yy / r * .65 + z * .7), 0, 1)
    spec = np.clip(1 - np.hypot(xx + r * .34, yy + r * .42) / (r * .42), 0, 1) ** 2
    col = np.array(metal, np.float32)[None, None, :] * (.55 + 1.5 * lam[..., None]) + spec[..., None] * 190
    col += ((RNG.random(d.shape) - .5) * 34)[..., None]
    alpha = np.clip((1 - d) * r / K + .5, 0, 1) * 255
    layer.alpha_composite(img(np.dstack([col, alpha])), pos)


def studs(base, points):
    lay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    for p in points:
        stud(lay, *p)
    base.paste(lay, (0, 0), lay)


def poly_mask(size, pts):
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return m


def arch_pts(cx, top, half, bottom, n=90):
    spring = top + half
    pts = [(cx - half, bottom)]
    for i in range(n + 1):
        t = math.pi + math.pi * i / n
        pts.append((cx + half * math.cos(t), spring + half * math.sin(t)))
    return pts + [(cx + half, bottom)]


def drop_shadow(base, mask, offset=(14, 18), blur=18, strength=.45):
    """Darken the wall under `mask`, working only on its bounding box."""
    box = mask.getbbox()
    if not box:
        return
    pad = (max(offset) + 3 * blur) * K
    box = (max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, base.size[0]), min(box[3] + pad, base.size[1]))
    part = mask.crop(box)
    m = Image.new("L", part.size, 0)                  # paste, not ImageChops.offset: that wraps around
    m.paste(part, (offset[0] * K, offset[1] * K))
    m = m.filter(ImageFilter.GaussianBlur(blur * K))
    base.paste((4, 14, 30), box, m.point(lambda v: int(v * strength)))


def put(base, texture_fn, mask):
    """Fill `mask` with texture_fn(w, h), generating only its bounding box."""
    box = mask.getbbox()
    base.paste(texture_fn(box[2] - box[0], box[3] - box[1]), box[:2], mask.crop(box))


# ---------- ornaments ----------
def tiles(w, h, cell, seed=3):
    """Hand-cut zellige: eight-point stars and crosses, each glaze a little different."""
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (w, h), (222, 222, 214))
    d = ImageDraw.Draw(im)
    jit = lambda c: tuple(int(np.clip(v + rng.normal(0, 11), 0, 255)) for v in c)
    for j in range(-1, h // cell + 2):
        for i in range(-1, w // cell + 2):
            cx, cy = i * cell + cell / 2, j * cell + cell / 2
            star = []
            for k in range(16):
                r = cell * (.485 if k % 2 == 0 else .355)
                a = k * math.pi / 8
                star.append((cx + r * math.cos(a) + rng.normal(0, cell * .006), cy + r * math.sin(a) + rng.normal(0, cell * .006)))
            d.polygon(star, fill=jit(DEEP if (i + j) % 2 else BLUE))
            r = cell * .21
            d.polygon([(cx + r * math.cos(k * math.pi / 4 + math.pi / 8), cy + r * math.sin(k * math.pi / 4 + math.pi / 8)) for k in range(8)], fill=jit((238, 240, 238)))
            d.ellipse([cx - r * .45, cy - r * .45, cx + r * .45, cy + r * .45], fill=jit(SUN if (i + j) % 2 else SKY))
            x, y, s = i * cell, j * cell, cell * .24
            d.polygon([(x, y - s), (x + s * .36, y - s * .36), (x + s, y), (x + s * .36, y + s * .36), (x, y + s), (x - s * .36, y + s * .36), (x - s, y), (x - s * .36, y - s * .36)], fill=jit(SKY))
    a = np.asarray(im, np.float32)
    a = a + ((noise(w, h, 30 * K, 4) - .5) * 30 + (noise(w, h, 3 * K, 2) - .5) * 22)[..., None]
    a += (np.clip(noise(w, h, 46 * K, 2) - .62, 0, 1) * 260)[..., None]
    return img(a)


def bougainvillea(base, cx, cy, spread, count, seed):
    """Branches, leaves and papery bracts in loose layers. cx, cy, spread in draw pixels."""
    rng = np.random.default_rng(seed)
    lay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for _ in range(14):
        x, y, a = cx, cy, rng.uniform(0, math.tau)
        for _ in range(int(rng.integers(6, 13))):
            a += rng.normal(0, .35)
            nx, ny = x + math.cos(a) * spread * .11, y + math.sin(a) * spread * .11 + spread * .02
            d.line([(x, y), (nx, ny)], fill=(70, 62, 40, 255), width=3 * K)
            x, y = nx, ny

    def leaf(x, y, size, angle, colour, vein):
        pts = []
        for i in range(21):
            t = i / 20 * math.tau
            r = size * (1 - .15 * math.cos(2 * t))
            px, py = r * math.cos(t), r * .62 * math.sin(t) * (1 - .25 * math.cos(t))
            pts.append((x + px * math.cos(angle) - py * math.sin(angle), y + px * math.sin(angle) + py * math.cos(angle)))
        d.polygon(pts, fill=colour)
        d.line([(x - size * .8 * math.cos(angle), y - size * .8 * math.sin(angle)), (x + size * .8 * math.cos(angle), y + size * .8 * math.sin(angle))], fill=vein, width=K)

    for k in range(count):
        x = cx + rng.normal(0, spread * .34)
        y = cy + abs(rng.normal(0, spread * .26)) - spread * .12
        if rng.random() < .28:
            leaf(x, y, rng.uniform(15, 26) * K, rng.uniform(0, math.tau), (44, int(rng.integers(90, 140)), 64, 255), (150, 190, 120, 200))
        else:
            tone = [(150, 20, 96), (196, 32, 118), (226, 58, 140), (244, 108, 170)][min(int(k / count * 4 + rng.random()), 3)]
            for p in range(3):
                an = p * math.tau / 3 + rng.uniform(0, 1)
                leaf(x + math.cos(an) * 9 * K, y + math.sin(an) * 9 * K, rng.uniform(11, 17) * K, an, (*tone, 255), (255, 190, 220, 180))
            d.ellipse([x - 3 * K, y - 3 * K, x + 3 * K, y + 3 * K], fill=(252, 236, 160, 255))
    a = np.asarray(lay, np.float32).copy()
    a[..., :3] += ((noise(*base.size, 7 * K, 3) - .5) * 55)[..., None]
    lay = img(a)
    drop_shadow(base, lay.getchannel("A"), (10, 16), 8, .35)
    base.paste(lay, (0, 0), lay.getchannel("A"))


def door(base, cx, top, half, bottom, plate=None):
    """Stone surround, painted leaves, studwork, knockers. `plate` = (big, small) text."""
    size = base.size
    ring = half * .17
    outer = poly_mask(size, arch_pts(cx, top - ring, half + ring, bottom))
    drop_shadow(base, outer)
    put(base, lambda w, h: plaster(w, h, STONE, 1.5), outer)
    spring = top + half
    for i in range(15):                                    # arch stones, alternate ones darker
        a0, a1 = math.pi + i * math.pi / 15, math.pi + (i + 1) * math.pi / 15
        quad = [(cx + r * math.cos(a), spring + r * math.sin(a)) for r, a in ((half, a0), (half + ring, a0), (half + ring, a1), (half, a1))]
        if i % 2:
            colour = (112, 150, 196) if i == 7 else (188, 152, 104)
            put(base, lambda w, h: plaster(w, h, colour, 1.4), poly_mask(size, quad))
        ImageDraw.Draw(base).line([quad[0], quad[1]], fill=(116, 92, 62), width=3 * K)
    d = ImageDraw.Draw(base)
    for y in np.arange(spring + ring * .9, bottom, ring * 1.1):
        for s in (-1, 1):
            d.line([(cx + s * half, y + RNG.uniform(-3, 3) * K), (cx + s * (half + ring), y + RNG.uniform(-3, 3) * K)], fill=(116, 92, 62), width=3 * K)
    inner = poly_mask(size, arch_pts(cx, top, half, bottom))
    put(base, wood_door, inner)
    shade = ImageChops.subtract(inner, ImageChops.offset(inner, 9 * K, 11 * K)).filter(ImageFilter.GaussianBlur(7 * K))
    base.paste((2, 16, 40), (0, 0), ImageChops.multiply(shade, inner))
    r, pts = half * .026, []
    for frac, step in ((.90, 7.5), (.76, 9), (.62, 12)):    # arched rows
        for a in np.arange(186, 355, step):
            t = math.radians(a)
            pts.append((cx + half * frac * math.cos(t), spring + half * frac * math.sin(t), r))
    for rr, n in ((0, 1), (half * .12, 8), (half * .23, 16)):   # sunburst
        for i in range(n):
            t = i * math.tau / n
            pts.append((cx + rr * math.cos(t), spring - half * .30 + rr * math.sin(t), r * (1.6 if rr == 0 else 1)))
    low = spring + half * (.62 if plate else .25)
    span = bottom - low
    gold = []
    for s in (-1, 1):
        mx, my = cx + s * half * .48, low + span * .34
        rad = min(half * .25, span * .22)
        for i in range(24):                                 # a rosette on each leaf
            t = i * math.tau / 24
            pts.append((mx + rad * math.cos(t), my + rad * math.sin(t), r))
        for i in range(6):
            t = i * math.tau / 6
            pts.append((mx + rad * .4 * math.cos(t), my + rad * .4 * math.sin(t), r * .9))
        gold.append((mx, my, r * 1.8, (132, 98, 36)))
        for i in range(6):
            pts.append((cx + s * half * (.12 + .15 * i), bottom - span * .10, r))
            pts.append((cx + s * half * (.12 + .15 * i), bottom - span * .18 - abs(i - 2.5) * r * 1.4, r * .8))
    studs(base, pts + gold)
    d = ImageDraw.Draw(base)
    d.line([(cx, top + 6 * K), (cx, bottom)], fill=(4, 24, 56), width=5 * K)
    for s in (-1, 1):                                       # brass knockers
        kx, ky, kr = cx + s * half * .11, low + span * .04, half * .075
        for off, col, wd in (((4, 6), (3, 20, 46), 7), ((0, 0), (150, 112, 40), 7), ((-1, -2), (236, 196, 96), 3)):
            d.ellipse([kx - kr + off[0] * K, ky - kr + off[1] * K, kx + kr + off[0] * K, ky + kr + off[1] * K], outline=col, width=wd * K)
        studs(base, [(kx, ky - kr, r * 1.3, (150, 112, 40))])
        d = ImageDraw.Draw(base)
    if plate:
        y0, y1 = spring + half * .06, spring + half * .54
        box = [(cx - half * .93, y0), (cx + half * .93, y0 + RNG.uniform(-2, 2) * K), (cx + half * .93, y1), (cx - half * .93, y1 + RNG.uniform(-2, 2) * K)]
        m = poly_mask(size, box)
        drop_shadow(base, m, (8, 12), 9, .5)
        put(base, lambda w, h: paint(w, h, SUN, .55, "x"), m)
        d = ImageDraw.Draw(base)
        d.text((cx, y0 + (y1 - y0) * .40), plate[0], font=font("Bold", half * .34 / K), fill=(40, 24, 0), anchor="mm")
        d.text((cx, y0 + (y1 - y0) * .82), plate[1], font=font("Medium", half * .068 / K), fill=(40, 24, 0), anchor="mm")


# ---------- type and finish ----------
def font(weight, px):
    return ImageFont.truetype(FONT.format(weight), int(px * K))


def text(base, x, y, s, px, colour=INK, weight="Regular", anchor="la", spacing=.3):
    d = ImageDraw.Draw(base)
    for i, line in enumerate(s.split("\n")):
        d.text((x * K, (y + i * px * (1 + spacing)) * K), line, font=font(weight, px), fill=colour, anchor=anchor)


def panel(base, box, colour=WHITE, rough=2.2, shadow=True, tex=.6):
    """A hand-cut board: wobbly edge, textured face, soft shadow."""
    x0, y0, x1, y1 = [v * K for v in box]
    pts = []
    for (ax, ay), (bx, by) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        n = max(int(math.hypot(bx - ax, by - ay) / (26 * K)), 1)
        for i in range(n):
            t = i / n
            pts.append((ax + (bx - ax) * t + RNG.normal(0, rough * K * .6), ay + (by - ay) * t + RNG.normal(0, rough * K * .6)))
    m = poly_mask(base.size, pts)
    if shadow:
        drop_shadow(base, m, (7, 10), 10, .30)
    if colour == WHITE:
        put(base, lambda w, h: plaster(w, h, (250, 251, 252), .45), m)
    else:
        put(base, lambda w, h: paint(w, h, colour, tex, "x"), m)


def wall(w, h, colour=PLASTER, border=0):
    base = plaster(w * K, h * K, colour) if colour == PLASTER else paint(w * K, h * K, colour, .8)
    if border:
        base.paste(tiles(w * K, border * K, border * K), (0, (h - border) * K))
        ImageDraw.Draw(base).line([(0, (h - border) * K), (w * K, (h - border) * K)], fill=(96, 84, 66), width=4 * K)
    return base


def save(base, path):
    w, h = base.size[0] // K, base.size[1] // K
    a = np.asarray(base.resize((w, h), Image.LANCZOS), np.float32)
    a = a + RNG.normal(0, 4.2, a.shape[:2])[..., None]                # film grain
    yy, xx = np.mgrid[0:h, 0:w]
    a *= 1 - .10 * (np.hypot((xx - w / 2) / w, (yy - h / 2) / h) ** 2 * 2)[..., None]
    out = img(a)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path, **({"quality": 88} if path.suffix == ".jpg" else {"optimize": True}))
    print(path.relative_to(ROOT), out.size, flush=True)


# ---------- scenes ----------
def cover(w, h, path, wide=False):
    base = wall(w, h, PLASTER, 96)
    plate = ("70.5%", "79 of 112 price moves, 2023-2026")
    if wide:
        door(base, 1220 * K, 118 * K, 270 * K, (h - 96) * K, plate)
        bougainvillea(base, 1500 * K, 70 * K, 300 * K, 620, 11)
        text(base, 90, 170, "A headline knocks.\nWhich way does\nthe stock go?", 80, INK, "Bold", spacing=.16)
        text(base, 94, 500, "French news and the Tunis stock exchange.\nA short list of words says up, down, or nothing.", 29, (60, 74, 96))
    else:
        door(base, 540 * K, 430 * K, 330 * K, (h - 96) * K, plate)
        bougainvillea(base, 990 * K, 300 * K, 290 * K, 520, 11)
        text(base, 70, 66, "A headline knocks.\nWhich way does\nthe stock go?", 74, INK, "Bold", spacing=.14)
    save(base, path)


def questions(w, h, path):
    base = wall(w, h, BLUE)
    text(base, 70, 70, "Four questions\nat the door", 76, WHITE, "Bold", spacing=.14)
    rows = [("Which company?", "The name is matched to a listed stock."), ("Could anyone trade on it yet?", "Only news out while the market is shut."),
            ("Is it about results?", "Profit, revenue, sales, banking income."), ("Better or worse?", "Better means up. Worse means down.")]
    for i, (q, a) in enumerate(rows):
        y = 300 + i * ((h - 350) // 4)
        inset = [0, 14, 4, 18][i]
        panel(base, (70 + inset, y, w - 70 - inset // 2, y + 190), SUN if i == 3 else WHITE)
        studs(base, [(sx * K, sy * K, 9 * K, (130, 96, 36)) for sx in (102 + inset, w - 100 - inset) for sy in (y + 30, y + 160)])
        text(base, 140 + inset, y + 48, q, 44, INK, "Bold")
        text(base, 140 + inset, y + 116, a, 30, (58, 62, 78))
    save(base, path)


def example(w, h, path):
    base = wall(w, h, PLASTER, 96)
    text(base, 70, 60, "One headline,\none answer", 72, INK, "Bold", spacing=.14)
    panel(base, (60, 280, w - 60, 540))
    text(base, 100, 312, "20 October 2026, 08:54. The market is still shut.", 26, (90, 100, 120))
    f = font("Medium", 40)

    def line(y, parts):
        x = 100 * K
        for s, mark in parts:
            wd = ImageDraw.Draw(base).textlength(s.rstrip(), font=f)
            if mark:
                panel(base, (x / K - 6, y - 4, (x + wd) / K + 8, y + 52), mark, 1.6, False, .7)
            d = ImageDraw.Draw(base)
            d.text((x, y * K), s, font=f, fill=INK)
            x += d.textlength(s, font=f)

    line(375, [("Land'Or annonce des ", None), ("revenus ", (178, 206, 236)), ("en", None)])
    line(448, [("hausse ", SUN), ("de 16 % à fin septembre", None)])
    panel(base, (60, 590, 330, 690), BLUE)
    text(base, 195, 640, "Call: up", 46, WHITE, "Bold", "mm")
    panel(base, (60, 730, w - 60, 1180))
    lo, hi = 13.6, 15.0
    pts = [((130 + i * 160) * K, (1100 - (v - lo) / (hi - lo) * 300) * K) for i, (_, v) in enumerate(LANDOR)]
    d = ImageDraw.Draw(base)
    for y in (840, 970, 1100):
        d.line([(110 * K, y * K), (970 * K, y * K)], fill=(206, 214, 226), width=K)

    def brush(a, b, colour, wd):
        for _ in range(260):
            t = RNG.random()
            x = a[0] + (b[0] - a[0]) * t + RNG.normal(0, wd * .22 * K)
            y = a[1] + (b[1] - a[1]) * t + RNG.normal(0, wd * .22 * K)
            r = wd * K * RNG.uniform(.18, .42)
            d.ellipse([x - r, y - r, x + r, y + r], fill=colour)
        d.line([a, b], fill=colour, width=int(wd * K * .8))

    for a, b in zip(pts[:-2], pts[1:-1]):
        brush(a, b, INK, 7)
    brush(pts[-2], pts[-1], (10, 126, 92), 16)
    studs(base, [(*pts[-1], 22 * K, (12, 108, 80))])
    for (lab, _), p in zip(LANDOR, pts):
        text(base, p[0] / K, 1128, lab, 24, (90, 100, 120), "Regular", "ma")
    text(base, pts[-1][0] / K - 40, 752, "+6.0%", 52, (10, 116, 84), "Bold", "ra")
    save(base, path)


def mosaic(w, h, path, wide=False):
    """Every call of 2023-2026 as one glazed tile."""
    base = wall(w, h, PLASTER)
    cols, cell, x0, y0 = (20, 70, 100, 250) if wide else (10, 59, 245, 262)
    left = x0 - 24 if wide else 70
    text(base, left, 56, "Every call, one tile", 68, INK, "Bold")
    text(base, left + 2, 150, "140 calls on clear results headlines, 2023-2026", 30, (70, 82, 104))
    rows = math.ceil((RIGHT + WRONG + FLAT) / cols)
    panel(base, (x0 - 24, y0 - 24, x0 + cols * cell + 24, y0 + rows * cell + 24), (214, 208, 192), 2.5, True, .2)
    kinds = [BLUE] * RIGHT + [CORAL] * WRONG + [PALE] * FLAT
    for i, colour in enumerate(kinds):
        cx, cy = x0 + (i % cols) * cell, y0 + (i // cols) * cell
        panel(base, (cx + 3, cy + 3, cx + cell - 3, cy + cell - 3), colour, 1.8, False, .9)
        d = ImageDraw.Draw(base)
        d.line([((cx + 8) * K, (cy + 9) * K), ((cx + cell - 12) * K, (cy + 9) * K)], fill=tuple(min(c + 70, 255) for c in colour), width=2 * K)
        mid, r = ((cx + cell / 2) * K, (cy + cell / 2) * K), cell * .26 * K
        star = [(mid[0] + r * (1 if k % 2 == 0 else .55) * math.cos(k * math.pi / 8), mid[1] + r * (1 if k % 2 == 0 else .55) * math.sin(k * math.pi / 8)) for k in range(16)]
        d.line(star + star[:1], fill=tuple(min(c + 38, 255) for c in colour), width=2 * K)
    ly = y0 + rows * cell + 52
    xs = (0, 210, 440)
    for dx, colour, lab in zip(xs, (BLUE, CORAL, PALE), (f"{RIGHT} right", f"{WRONG} wrong", f"{FLAT} price did not move")):
        lx = (x0 if wide else 190) + dx
        panel(base, (lx, ly, lx + 36, ly + 36), colour, 1.2, False)
        text(base, lx + 50, ly + 18, lab, 27, INK, "Medium", "lm")
    if not wide:
        text(base, 70, h - 132, "When the price moved, 70.5% went\nthe way the headline said.", 38, INK, "Bold")
    save(base, path)


def chart(w, h, path, wide=False):
    base = wall(w, h, DEEP)
    text(base, 70, 60, "Only the first trade\nhears the knock" if not wide else "Only the first trade hears the knock", 66, WHITE, "Bold", spacing=.14)
    top = 340 if not wide else 260
    bot = h - 190
    text(base, 72, top - 80, "The same calls, judged on trades before and after", 28, (190, 208, 232))
    y = lambda v: bot - (v - .38) / .37 * (bot - top - 30)
    x = lambda i: 150 + i * (w - 220) / 15
    d = ImageDraw.Draw(base)
    for g in (.4, .5, .6, .7):
        for xx in range(130, w - 50, 16):
            d.line([(xx * K, y(g) * K), ((xx + (16 if g == .5 else 6)) * K, y(g) * K)], fill=WHITE if g == .5 else (84, 122, 176), width=(3 if g == .5 else 2) * K)
        text(base, 62, y(g), f"{g:.0%}", 24, (190, 208, 232), "Regular", "lm")
    for i, v in enumerate(PROFILE):
        hit = i == 5
        ImageDraw.Draw(base).line([(x(i) * K, y(.5) * K), (x(i) * K, y(v) * K)], fill=SUN if hit else (120, 156, 206), width=(12 if hit else 5) * K)
        studs(base, [(x(i) * K, y(v) * K, (30 if hit else 14) * K, (176, 126, 22) if hit else (78, 100, 134))])
    text(base, x(5) + 44, y(.705), "70.5%", 56, SUN, "Bold", "lm")
    for i, lab in ((0, "5 before"), (5, "first trade"), (10, "5 after"), (15, "10 after")):
        text(base, x(i), bot + 30, lab, 24, WHITE if i == 5 else (190, 208, 232), "Bold" if i == 5 else "Regular", "ma")
    if not wide:
        text(base, 70, h - 92, "2023-2026. 50% is a coin flip.", 28, (190, 208, 232))
    save(base, path)


def honest(w, h, path):
    base = wall(w, h, PLASTER, 96)
    bougainvillea(base, 990 * K, 90 * K, 230 * K, 330, 23)
    text(base, 70, 60, "What keeps it\nhonest", 74, INK, "Bold", spacing=.14)
    rows = [("Frozen first", "The rule was tagged in git before\nthe test years were scored."), ("Newer headlines", "September to December 2026:\n7 of 9 moves right, all good news."),
            ("Not the whole market", "It reads single companies.\nThe index is not proven."), ("Not advice", "One trade later the edge may be gone.\nTrading costs were not studied.")]
    for i, (a, b) in enumerate(rows):
        y = 292 + i * 232
        panel(base, (70, y, w - 70, y + 196))
        arch = poly_mask(base.size, arch_pts(160 * K, (y + 36) * K, 42 * K, (y + 160) * K))
        drop_shadow(base, arch, (5, 7), 5, .4)
        put(base, lambda pw, ph: wood_door(pw, ph, 4), arch)
        studs(base, [(sx * K, sy * K, 6 * K) for sx, sy in ((160, y + 66), (142, y + 92), (178, y + 92), (142, y + 126), (178, y + 126))])
        text(base, 240, y + 40, a, 40, INK, "Bold")
        text(base, 240, y + 100, b, 29, (58, 66, 84))
    save(base, path)


def invite(w, h, path):
    base = wall(w, h, PLASTER, 96)
    door(base, 540 * K, 420 * K, 300 * K, (h - 96) * K)
    bougainvillea(base, 110 * K, 560 * K, 190 * K, 300, 31)
    bougainvillea(base, 990 * K, 640 * K, 150 * K, 190, 37)
    text(base, 540, 66, "The door is open", 76, INK, "Bold", "ma")
    text(base, 540, 178, "Code, notebooks and every failed test", 32, (60, 74, 96), "Regular", "ma")
    panel(base, (150, 248, 930, 338), BLUE)
    text(base, 540, 293, "github.com/Botkraker/MarketPrediction", 34, WHITE, "Bold", "mm")
    save(base, path)


if __name__ == "__main__":
    post, repo = ROOT / "linkedin" / "door", ROOT / "docs" / "assets" / "door"
    cover(1080, 1350, post / "1_cover.png")
    questions(1080, 1350, post / "2_questions.png")
    example(1080, 1350, post / "3_example.png")
    mosaic(1080, 1350, post / "4_mosaic.png")
    chart(1080, 1350, post / "5_first_trade.png")
    honest(1080, 1350, post / "6_honest.png")
    invite(1080, 1350, post / "7_open_door.png")
    cover(1600, 820, repo / "hero.jpg", wide=True)
    mosaic(1600, 940, repo / "mosaic.jpg", wide=True)
    chart(1600, 760, repo / "first_trade.jpg", wide=True)
    questions(1080, 1250, repo / "questions.jpg")
    example(1080, 1300, repo / "example.jpg")
