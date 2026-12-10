#!/usr/bin/env python3
"""Astral Age Sprint — procedural 80s New Age space-magic fantasy pilot.

Generates a 60-second vertical (720x1280, 24fps) MP4 with fully original,
procedurally drawn visuals (nebulae, ringed planet, crystal fields, glowing
sigils, chrome geometry, a hooded traveller who opens and closes the pilot)
and fully synthesized audio (synth pads + pentatonic plucks + shimmer).

No external assets: every pixel and every sample is computed here.
Writes video.mp4 next to this script (or --out PATH).
"""
import argparse
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 720, 1280
FPS = 24
DUR = 60.0
NFRAMES = int(FPS * DUR)
SHOTS = 8
SHOT_LEN = NFRAMES // SHOTS  # 180 frames = 7.5 s each

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


# ---------------------------------------------------------------- helpers
def lerp(a, b, t):
    return a + (b - a) * t


def vgrad(w, h, stops):
    """Vertical gradient. stops: list of (pos0..1, (r,g,b))."""
    ys = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    img = np.zeros((h, w, 3), dtype=np.float32)
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        m = np.clip((ys - p0) / max(p1 - p0, 1e-6), 0, 1)
        col = np.array(c0, dtype=np.float32) * (1 - m) + np.array(c1, dtype=np.float32) * m
        img += np.where((ys >= p0) & (ys <= p1), col, 0)
    return img


def add_nebula(img, rng, blobs):
    """Add soft coloured gaussian blobs. blobs: (cx, cy, sigma, (r,g,b), amp)."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx /= w
    yy /= h
    for cx, cy, sig, col, amp in blobs:
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig * sig)))
        for c in range(3):
            img[:, :, c] += g * col[c] * amp
    return np.clip(img, 0, 255)


def star_layer(rng, n, w=W, h=H, bright=255):
    """Transparent layer with stars (some with cross sparkle)."""
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for _ in range(n):
        x = rng.uniform(0, w)
        y = rng.uniform(0, h)
        r = rng.uniform(0.6, 2.2)
        a = int(rng.uniform(90, bright))
        col = (255, 255, 255, a)
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
        if rng.random() < 0.12:  # sparkle cross
            L = r * 5
            d.line([x - L, y, x + L, y], fill=(255, 255, 255, a // 2), width=1)
            d.line([x, y - L, x, y + L], fill=(255, 255, 255, a // 2), width=1)
    return lay


def radial_glow(size, color, alpha=255):
    """Soft radial glow disc, RGBA."""
    s = size
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    cx = cy = s / 2
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (s / 2)
    a = np.clip(1 - dist, 0, 1) ** 2 * alpha
    arr = np.zeros((s, s, 4), dtype=np.uint8)
    arr[:, :, 0] = color[0]
    arr[:, :, 1] = color[1]
    arr[:, :, 2] = color[2]
    arr[:, :, 3] = a.astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def draw_text_spaced(img, cx, y, text, font, fill, spacing=8, glow=None):
    """Centred text with letter spacing; optional glow colour drawn behind."""
    d = ImageDraw.Draw(img, "RGBA")
    widths = []
    total = 0
    for ch in text:
        wch = d.textlength(ch, font=font)
        widths.append(wch)
        total += wch + spacing
    total -= spacing
    x = cx - total / 2
    if glow is not None:
        for dx, dy in ((2, 2), (-2, 2), (2, -2), (-2, -2), (0, 3), (0, -3)):
            xx = x
            for ch, wch in zip(text, widths):
                d.text((xx + dx, y + dy), ch, font=font, fill=glow)
                xx += wch + spacing
    xx = x
    for ch, wch in zip(text, widths):
        d.text((xx, y), ch, font=font, fill=fill)
        xx += wch + spacing
    return total


def traveller(size=520, arm_raised=False):
    """Hooded traveller silhouette, RGBA. size = height in px."""
    wdt = int(size * 0.52)
    lay = Image.new("RGBA", (wdt, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    ink = (12, 8, 26, 255)
    cx = wdt // 2
    s = size / 520.0
    # cloak: tapered, flared at the hem
    d.polygon([(cx - 52 * s, 118 * s), (cx + 52 * s, 118 * s),
               (cx + 88 * s, 470 * s), (cx + 104 * s, size - 4),
               (cx - 104 * s, size - 4), (cx - 88 * s, 470 * s)],
              fill=ink)
    # shoulders / hood peak
    d.polygon([(cx - 46 * s, 128 * s), (cx + 46 * s, 128 * s),
               (cx + 34 * s, 84 * s), (cx - 34 * s, 84 * s)], fill=ink)
    d.ellipse([cx - 40 * s, 30 * s, cx + 40 * s, 110 * s], fill=ink)
    d.polygon([(cx - 38 * s, 78 * s), (cx, 2), (cx + 38 * s, 78 * s)], fill=ink)
    # face shadow with two star eyes
    d.ellipse([cx - 24 * s, 52 * s, cx + 24 * s, 100 * s], fill=(4, 2, 10, 255))
    for ex in (-9, 9):
        d.ellipse([cx + ex * s - 2.5, 72 * s - 2.5, cx + ex * s + 2.5, 72 * s + 2.5],
                  fill=(150, 240, 255, 255))
    if arm_raised:
        # raised right arm, holding a glowing orb
        d.polygon([(cx + 30 * s, 140 * s), (cx + 108 * s, 34 * s),
                   (cx + 122 * s, 52 * s), (cx + 52 * s, 158 * s)], fill=ink)
        orb = radial_glow(90, (120, 235, 255), 255)
        lay.alpha_composite(orb, (int(cx + 96 * s - 45), int(8 * s)))
    else:
        # staff in the right hand, orb on top
        d.line([cx + 78 * s, 130 * s, cx + 92 * s, size - 8], fill=ink, width=int(7 * s))
        orb = radial_glow(80, (140, 220, 255), 255)
        lay.alpha_composite(orb, (int(cx + 78 * s - 40), int(96 * s)))
    return lay


def planet_layer(rng):
    """Ringed planet on transparent layer, 760x760."""
    S = 760
    lay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    cx = cy = S // 2
    R = 250
    # back ring (flat ellipse, behind planet)
    d.ellipse([cx - 350, cy - 52, cx + 350, cy + 52], outline=(190, 170, 220, 200), width=14)
    d.ellipse([cx - 330, cy - 40, cx + 330, cy + 40], outline=(120, 110, 160, 160), width=5)
    # planet disc with horizontal bands
    disc = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dd = ImageDraw.Draw(disc)
    bands = [(214, 130, 170), (168, 96, 168), (232, 176, 120), (120, 90, 170),
             (200, 120, 160), (90, 70, 150)]
    y = cy - R
    bh = 2 * R / len(bands)
    for i, col in enumerate(bands):
        dd.rectangle([cx - R, y + i * bh, cx + R, y + (i + 1) * bh], fill=col + (255,))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).ellipse([cx - R, cy - R, cx + R, cy + R], fill=255)
    disc.putalpha(Image.composite(disc.split()[3], Image.new("L", (S, S), 0), mask))
    # soft terminator shadow on the right side
    sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(sh).ellipse([cx - R + 130, cy - R, cx + R, cy + R], fill=(20, 10, 50, 110))
    sh.putalpha(Image.composite(sh.split()[3], Image.new("L", (S, S), 0), mask))
    lay.alpha_composite(disc)
    lay.alpha_composite(sh)
    # front ring (lower arc only)
    d.ellipse([cx - 350, cy - 52, cx + 350, cy + 52], outline=(220, 200, 240, 230), width=12)
    d.rectangle([0, 0, S, cy - 4], fill=(0, 0, 0, 0))  # keep full ring; planet covers top
    # re-cover the top half of the ring with planet: redraw disc clipped top
    lay.alpha_composite(disc)
    lay.alpha_composite(sh)
    return lay


def sigil_layer(size=560):
    """Glowing magic circle: concentric rings + rune ticks + inner star."""
    lay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    c = size // 2
    gold = (255, 214, 120, 235)
    cyan = (120, 235, 255, 235)
    for r, col, wd in ((250, gold, 6), (222, cyan, 3), (150, gold, 4), (96, cyan, 3)):
        d.ellipse([c - r, c - r, c + r, c + r], outline=col, width=wd)
    rng = np.random.default_rng(7)
    for k in range(24):  # rune ticks around the outer ring
        a = 2 * math.pi * k / 24
        x0, y0 = c + 232 * math.cos(a), c + 232 * math.sin(a)
        x1, y1 = c + 246 * math.cos(a), c + 246 * math.sin(a)
        d.line([x0, y0, x1, y1], fill=gold, width=4)
        if k % 3 == 0:
            mx, my = c + 200 * math.cos(a), c + 200 * math.sin(a)
            d.ellipse([mx - 7, my - 7, mx + 7, my + 7], outline=cyan, width=3)
    # inner 8-point star
    pts = []
    for k in range(16):
        r = 88 if k % 2 == 0 else 34
        a = 2 * math.pi * k / 16 - math.pi / 2
        pts.append((c + r * math.cos(a), c + r * math.sin(a)))
    d.polygon(pts, outline=cyan, width=4)
    d.ellipse([c - 26, c - 26, c + 26, c + 26], outline=gold, width=4)
    return lay


def crystal_field(rng, w=W, h=620, y0=760):
    """Glowing crystal cluster layer (transparent)."""
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    cols = [(110, 230, 255), (255, 120, 220), (170, 140, 255), (120, 255, 210)]
    xs = sorted(rng.uniform(0, w, 14))
    for x in xs:
        cw = rng.uniform(36, 90)
        ch = rng.uniform(150, 420)
        col = cols[int(rng.integers(0, len(cols)))]
        glow = radial_glow(int(cw * 3), col, 90)
        lay.alpha_composite(glow, (int(x - cw * 1.5), int(h - ch - cw)))
        base = h
        d.polygon([(x - cw / 2, base), (x - cw / 2 + 8, base - ch),
                   (x + cw / 4, base - ch - 46), (x + cw / 2, base)],
                  fill=col + (235,))
        d.polygon([(x - cw / 2 + 8, base - ch), (x + cw / 4, base - ch - 46),
                   (x + cw / 2, base)], fill=(255, 255, 255, 90))
        d.line([(x - cw / 2, base), (x - cw / 2 + 8, base - ch),
                (x + cw / 4, base - ch - 46), (x + cw / 2, base)],
               fill=(255, 255, 255, 220), width=2)
    return lay


# ---------------------------------------------------------------- shot bases
def build_bases():
    rng = np.random.default_rng(11)
    bases = []
    # shot 0 — opening: indigo sky, big ringed planet, ridge, traveller + title
    img = vgrad(W, H, [(0.0, (16, 8, 44)), (0.45, (58, 28, 110)),
                       (0.75, (128, 52, 128)), (1.0, (24, 10, 48))])
    img = add_nebula(img, rng, [(0.72, 0.30, 0.30, (255, 110, 170), 0.55),
                                (0.18, 0.18, 0.24, (90, 160, 255), 0.5)])
    base = Image.fromarray(img.astype(np.uint8), "RGB").convert("RGBA")
    base.alpha_composite(star_layer(rng, 260))
    pl = planet_layer(rng).resize((560, 560))
    base.alpha_composite(pl, (90, 60))
    # ridge
    d = ImageDraw.Draw(base)
    d.polygon([(0, 1080), (180, 1000), (360, 1050), (540, 990), (720, 1040), (720, 1280), (0, 1280)],
              fill=(14, 8, 30, 255))
    bases.append(base)
    # shot 1 — crystal field, teal sky
    img = vgrad(W, H, [(0.0, (8, 20, 52)), (0.5, (26, 70, 110)), (0.8, (90, 50, 130)), (1.0, (10, 8, 34))])
    img = add_nebula(img, rng, [(0.25, 0.25, 0.28, (80, 220, 255), 0.5),
                                (0.8, 0.45, 0.26, (255, 110, 200), 0.45)])
    base = Image.fromarray(img.astype(np.uint8), "RGB").convert("RGBA")
    base.alpha_composite(star_layer(rng, 240))
    base.alpha_composite(crystal_field(rng), (0, 660))
    d = ImageDraw.Draw(base)
    d.polygon([(0, 1180), (720, 1180), (720, 1280), (0, 1280)], fill=(10, 8, 30, 255))
    bases.append(base)
    # shot 2 — sigil night, dark violet
    img = vgrad(W, H, [(0.0, (20, 8, 52)), (0.55, (70, 30, 120)), (1.0, (14, 8, 36))])
    img = add_nebula(img, rng, [(0.5, 0.2, 0.3, (200, 120, 255), 0.5)])
    base = Image.fromarray(img.astype(np.uint8), "RGB").convert("RGBA")
    base.alpha_composite(star_layer(rng, 300))
    bases.append(base)
    # shot 3 — chrome geometry, magenta sky
    img = vgrad(W, H, [(0.0, (40, 10, 70)), (0.5, (130, 50, 130)), (0.8, (60, 40, 140)), (1.0, (12, 8, 40))])
    img = add_nebula(img, rng, [(0.7, 0.3, 0.3, (255, 120, 180), 0.55),
                                (0.2, 0.6, 0.24, (120, 180, 255), 0.45)])
    base = Image.fromarray(img.astype(np.uint8), "RGB").convert("RGBA")
    base.alpha_composite(star_layer(rng, 260))
    bases.append(base)
    # shot 4 — nebula swirl, pink/cyan
    img = vgrad(W, H, [(0.0, (12, 8, 46)), (0.5, (72, 32, 110)), (1.0, (16, 10, 44))])
    img = add_nebula(img, rng, [(0.5, 0.42, 0.22, (255, 120, 190), 0.42),
                                (0.3, 0.3, 0.15, (100, 200, 255), 0.4),
                                (0.75, 0.6, 0.14, (255, 200, 120), 0.3)])
    base = Image.fromarray(img.astype(np.uint8), "RGB").convert("RGBA")
    base.alpha_composite(star_layer(rng, 320))
    # spiral arms around the nebula heart
    d = ImageDraw.Draw(base, "RGBA")
    for k, (r0, a0, a1, col) in enumerate([
            (90, 10, 200, (255, 150, 200, 70)), (140, 120, 300, (140, 210, 255, 65)),
            (190, 210, 30, (255, 190, 140, 60)), (240, 300, 120, (200, 150, 255, 55)),
            (290, 40, 220, (255, 150, 200, 45))]):
        d.arc([360 - r0, 540 - r0, 360 + r0, 540 + r0], a0, a1, fill=col, width=16)
    d = ImageDraw.Draw(base)
    d.polygon([(0, 1180), (720, 1180), (720, 1280), (0, 1280)], fill=(12, 8, 32, 255))
    bases.append(base)
    # shot 5 — portal approach, deep blue with light ahead
    img = vgrad(W, H, [(0.0, (10, 12, 50)), (0.5, (40, 40, 110)), (1.0, (10, 8, 36))])
    img = add_nebula(img, rng, [(0.5, 0.35, 0.3, (140, 180, 255), 0.5)])
    base = Image.fromarray(img.astype(np.uint8), "RGB").convert("RGBA")
    base.alpha_composite(star_layer(rng, 260))
    d = ImageDraw.Draw(base)
    d.polygon([(0, 1120), (720, 1120), (720, 1280), (0, 1280)], fill=(12, 8, 32, 255))
    bases.append(base)
    # shot 6 — through the portal: gold-white burst
    img = vgrad(W, H, [(0.0, (255, 230, 180)), (0.35, (255, 190, 120)),
                       (0.7, (200, 120, 170)), (1.0, (60, 30, 90))])
    base = Image.fromarray(img.astype(np.uint8), "RGB").convert("RGBA")
    base.alpha_composite(star_layer(rng, 120))
    bases.append(base)
    # shot 7 — finale: dawn nebula, star bridge, traveller returns
    img = vgrad(W, H, [(0.0, (24, 10, 60)), (0.45, (110, 50, 130)),
                       (0.75, (220, 110, 110)), (1.0, (30, 14, 50))])
    img = add_nebula(img, rng, [(0.5, 0.3, 0.32, (255, 150, 140), 0.6),
                                (0.15, 0.2, 0.22, (140, 160, 255), 0.5)])
    base = Image.fromarray(img.astype(np.uint8), "RGB").convert("RGBA")
    base.alpha_composite(star_layer(rng, 300))
    pl = planet_layer(rng).resize((300, 300))
    base.alpha_composite(pl, (430, 90))
    d = ImageDraw.Draw(base)
    # star bridge: glowing path from bottom centre to horizon
    d.polygon([(250, 1280), (470, 1280), (398, 980), (322, 980)], fill=(255, 220, 160, 255))
    d.polygon([(220, 1280), (500, 1280), (406, 980), (314, 980)], outline=(255, 240, 200, 160), width=3)
    bases.append(base)
    return bases


# ---------------------------------------------------------------- per-frame
def chrome_torus(size=420):
    """Metallic torus on transparent layer."""
    lay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    c = size // 2
    R, r = 150, 46
    # torus body: gradient ring via concentric ellipses
    for k in range(r, 0, -2):
        shade = int(lerp(40, 235, k / r))
        d.ellipse([c - R - k, c - (R + k) // 2, c + R + k, c + (R + k) // 2],
                  outline=(shade, shade + 10, min(255, shade + 60), 255), width=2)
    d.ellipse([c - R - 10, c - (R + 10) // 2, c + R + 10, c + (R + 10) // 2],
              outline=(255, 255, 255, 200), width=3)
    return lay


def pyramid(size=300):
    lay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    c = size // 2
    apex = (c, 20)
    d.polygon([apex, (c - 130, size - 30), (c, size - 30)], fill=(150, 170, 220, 255))
    d.polygon([apex, (c, size - 30), (c + 130, size - 30)], fill=(90, 100, 170, 255))
    d.polygon([apex, (c - 130, size - 30), (c + 130, size - 30)], outline=(230, 240, 255, 255), width=3)
    return lay


def render_frame(fi, bases, assets):
    shot = min(fi // SHOT_LEN, SHOTS - 1)
    t = (fi % SHOT_LEN) / SHOT_LEN  # 0..1 inside the shot
    base = bases[shot]
    # gentle zoom-in over the shot
    z = 1.0 + 0.05 * t
    zw, zh = int(W * z), int(H * z)
    frame = base.resize((zw, zh), Image.BILINEAR).crop(
        ((zw - W) // 2, (zh - H) // 2, (zw + W) // 2, (zh + H) // 2)).convert("RGBA")
    d = ImageDraw.Draw(frame, "RGBA")
    trav, trav_up, sigil, torus, pyr, twinkle, glow_cyan, glow_gold, glow_pink = assets

    if shot == 0:
        # opening: traveller on the ridge, title
        bob = int(4 * math.sin(t * math.pi * 2))
        tr = trav.resize((150, 433))
        frame.alpha_composite(tr, (300, 640 + bob))
        frame.alpha_composite(twinkle, (0, 0))
        title = ImageFont.truetype(FONT_BOLD, 64)
        sub = ImageFont.truetype(FONT_REG, 28)
        draw_text_spaced(frame, W // 2, 1095, "ASTRAL AGE", title,
                         (255, 246, 220, 255), spacing=8,
                         glow=(120, 60, 200, 220))
        draw_text_spaced(frame, W // 2, 1185, "A NEW AGE BEGINS", sub,
                         (200, 230, 255, 235), spacing=8)
    elif shot == 1:
        # walking through the crystal field
        x = int(lerp(60, 470, t))
        bob = int(abs(math.sin(t * math.pi * 6)) * -8)
        tr = trav.resize((130, 375))
        frame.alpha_composite(tr, (x, 800 + bob))
        glow = glow_cyan.copy()
        glow.putalpha(glow.split()[3].point(lambda a: int(a * (0.55 + 0.35 * math.sin(t * 9)))))
        frame.alpha_composite(glow, (60, 700))
    elif shot == 2:
        # sigil conjuring, traveller raises arm
        ang = t * 40
        sg = sigil.rotate(ang, resample=Image.BICUBIC, center=(280, 280))
        frame.alpha_composite(sg, (80, 330))
        core = radial_glow(200, (255, 220, 140), int(140 + 90 * math.sin(t * math.pi)))
        frame.alpha_composite(core, (260, 510))
        tr = trav_up.resize((120, 346))
        frame.alpha_composite(tr, (310, 900))
    elif shot == 3:
        # chrome geometry floats and turns
        tor = torus.rotate(0, resample=Image.BICUBIC)
        tw = int(420 * (0.9 + 0.1 * math.sin(t * math.pi)))
        tor2 = tor.resize((tw, int(tw * 0.85)))
        frame.alpha_composite(tor2, (150, 300 + int(14 * math.sin(t * 5))))
        py = pyr.resize((200, 200))
        frame.alpha_composite(py, (90, 780 + int(-10 * math.sin(t * 4))))
        py2 = pyr.resize((130, 130))
        frame.alpha_composite(py2, (500, 880 + int(12 * math.sin(t * 4 + 1))))
        frame.alpha_composite(glow_pink, (180, 260))
    elif shot == 4:
        # nebula swirl + shooting stars
        for k in range(2):
            st = (t * 1.4 + k * 0.5) % 1.0
            if st < 0.85:
                x0 = int(lerp(-60, 760, st))
                y0 = int(180 + k * 260 + st * 130)
                head = radial_glow(36, (255, 255, 255), int(220 * (1 - st)))
                frame.alpha_composite(head, (x0 - 18, y0 - 18))
                for j in range(10):
                    a = int(210 * (1 - j / 10) * (1 - st))
                    d.line([x0 - j * 12, y0 + j * 6, x0 - (j + 1) * 12, y0 + (j + 1) * 6],
                           fill=(255, 255, 255, max(a, 0)), width=3)
        tr = trav.resize((120, 346))
        frame.alpha_composite(tr, (315, 850))
    elif shot == 5:
        # portal opens, traveller walks toward it
        pw = int(lerp(60, 300, t))
        portal = radial_glow(500, (190, 225, 255), 230)
        portal = portal.resize((pw, 500))
        frame.alpha_composite(portal, (W // 2 - pw // 2, 380))
        d.ellipse([W // 2 - pw // 2, 380, W // 2 + pw // 2, 880],
                  outline=(255, 255, 255, 230), width=4)
        for k in range(5):  # light rays
            a = -0.9 + k * 0.45 + 0.1 * math.sin(t * 3)
            x1 = W // 2 + int(500 * math.sin(a))
            d.line([W // 2, 630, x1, 300], fill=(200, 230, 255, 60), width=10)
        sc = lerp(0.45, 0.8, t)
        tr = trav.resize((int(150 * sc), int(433 * sc)))
        frame.alpha_composite(tr, (int(W // 2 - 75 * sc), int(lerp(1010, 880, t))))
    elif shot == 6:
        # through the portal: burst of light, traveller at centre
        burst = int(120 + 260 * math.sin(min(t * 1.4, 1) * math.pi / 2))
        core = radial_glow(700, (255, 240, 200), 200)
        frame.alpha_composite(core, (10, 290))
        tr = trav.resize((190, 549))
        frame.alpha_composite(tr, (275, 620))
        rng = np.random.default_rng(100 + fi)
        for _ in range(48):  # sparks flying outward
            a = rng.uniform(0, 2 * math.pi)
            r0 = 60 + t * 380 * rng.uniform(0.5, 1.0)
            x = W // 2 + int(r0 * math.cos(a))
            y = 640 + int(r0 * 0.7 * math.sin(a))
            rr = int(rng.uniform(2, 5))
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(255, 240, 190, 220))
    else:
        # finale: traveller on the star bridge, title returns
        bob = int(3 * math.sin(t * math.pi * 2))
        tr = trav.resize((170, 491))
        frame.alpha_composite(tr, (285, 760 + bob))
        frame.alpha_composite(twinkle, (0, 0))
        title = ImageFont.truetype(FONT_BOLD, 64)
        sub = ImageFont.truetype(FONT_REG, 26)
        draw_text_spaced(frame, W // 2, 1120, "ASTRAL AGE", title,
                         (255, 246, 220, 255), spacing=12,
                         glow=(120, 60, 200, 220))
        draw_text_spaced(frame, W // 2, 1196, "EPISODE ONE · THE TRAVELLER", sub,
                         (210, 230, 255, 235), spacing=6)
    return frame.convert("RGB")


# ---------------------------------------------------------------- audio
def synth_audio(path, dur=DUR, sr=44100):
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr
    mix = np.zeros(n, dtype=np.float32)
    # pad chords, one per 15 s: Am9, Fmaj7, Cmaj7, Gadd9
    chords = [[110.0, 164.81, 246.94, 261.63],
              [87.31, 130.81, 164.81, 220.0],
              [130.81, 196.0, 246.94, 329.63],
              [98.0, 146.83, 220.0, 246.94]]
    seg = int(sr * 15)
    for ci, notes in enumerate(chords):
        s0, s1 = ci * seg, min((ci + 1) * seg, n)
        tt = t[s0:s1]
        env = np.minimum((tt - ci * 15) / 3.0, 1.0) * np.minimum(((ci + 1) * 15 - tt) / 3.0, 1.0)
        env = np.clip(env, 0, 1) ** 1.5
        lfo = 0.85 + 0.15 * np.sin(2 * np.pi * 0.07 * tt)
        for f in notes:
            mix[s0:s1] += 0.05 * np.sin(2 * np.pi * f * tt) * env * lfo
            mix[s0:s1] += 0.025 * np.sin(2 * np.pi * f * 2.003 * tt) * env * lfo
    # pentatonic plucks every 0.5 s
    scale = [220.0, 261.63, 293.66, 329.63, 392.0, 440.0, 523.25]
    rng = np.random.default_rng(5)
    order = [0, 2, 4, 3, 5, 4, 6, 5, 3, 2, 4, 6, 5, 3, 1, 2]
    for k in range(int(dur * 2)):
        f = scale[order[k % len(order)]] * (2 if k % 8 == 7 else 1)
        s0 = int(k * 0.5 * sr)
        ln = int(1.6 * sr)
        s1 = min(s0 + ln, n)
        tt = np.arange(s1 - s0, dtype=np.float32) / sr
        env = np.exp(-3.0 * tt)
        mix[s0:s1] += 0.11 * np.sin(2 * np.pi * f * tt) * env
        mix[s0:s1] += 0.04 * np.sin(2 * np.pi * f * 2 * tt) * env
    # soft shimmer: noise through a moving-average lowpass (vectorized)
    noise = rng.standard_normal(n).astype(np.float32)
    k = 441
    lp = np.convolve(noise, np.ones(k, dtype=np.float32) / k, mode="same")
    swell = 0.5 + 0.5 * np.sin(2 * np.pi * t / 30.0)
    mix += 0.012 * lp * swell * 6.0
    # fades + normalize
    fade = np.minimum(np.arange(n) / (2 * sr), 1.0) * np.minimum((n - np.arange(n)) / (2 * sr), 1.0)
    mix *= np.clip(fade, 0, 1)
    peak = np.max(np.abs(mix))
    mix = (mix / peak * 0.85) if peak > 0 else mix
    stereo = np.stack([mix, mix], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--frames", type=int, default=NFRAMES, help="frames to render (test)")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    out = args.out or os.path.join(here, "video.mp4")
    print("building shot bases ...", flush=True)
    bases = build_bases()
    rng = np.random.default_rng(3)
    assets = (
        traveller(520), traveller(520, arm_raised=True), sigil_layer(560),
        chrome_torus(420), pyramid(300), star_layer(rng, 90),
        radial_glow(420, (110, 230, 255), 120), radial_glow(420, (255, 210, 120), 120),
        radial_glow(420, (255, 120, 200), 110),
    )
    audio = os.path.join(here, "audio.wav")
    print("synthesizing audio ...", flush=True)
    synth_audio(audio)
    print("rendering + encoding ...", flush=True)
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-i", audio,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
           "-shortest", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fi in range(args.frames):
            frame = render_frame(fi, bases, assets)
            proc.stdin.write(frame.tobytes())
            if fi % 240 == 0:
                print(f"  frame {fi}/{args.frames}", flush=True)
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        print("ffmpeg failed", file=sys.stderr)
        sys.exit(1)
    print("wrote", out, os.path.getsize(out), "bytes", flush=True)


if __name__ == "__main__":
    main()
