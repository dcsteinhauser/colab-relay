"""Draw the Colab Relay.app icon: an original geometric GPU compute chip and a laptop joined by two arrows on a warm
amber-slate tile."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

S = 1024 * 4  # 4x supersampling for crisp edges
out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")


def s(v):
    return round(v * 4)


def gradient(size, top, bottom):
    g = Image.new("RGB", (1, 256))
    for y in range(256):
        t = y / 255
        g.putpixel((0, y), tuple(round(a + (b - a) * t) for a, b in zip(top, bottom)))
    return g.resize(size)


img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
box, radius = (s(100), s(100), s(924), s(924)), s(185)
shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
ImageDraw.Draw(shadow).rounded_rectangle((s(100), s(114), s(924), s(938)), radius, fill=(28, 16, 4, 125))
img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(s(18))))

mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle(box, radius, fill=255)
tile = gradient((S, S), (242, 153, 18), (146, 58, 10)).convert("RGBA")
tile.putalpha(mask)
img.alpha_composite(tile)
d = ImageDraw.Draw(img)

WHITE = (252, 249, 244)
DARK = (42, 26, 16)
GOLD = (255, 212, 96)
ORANGE = (249, 140, 28)
GREEN = (98, 232, 152)

# Top GPU cloud card with original geometric compute-core emblem + active green status LED.
d.rounded_rectangle((s(286), s(196), s(738), s(462)), s(36), fill=WHITE)
d.ellipse((s(322), s(230), s(350), s(258)), fill=GREEN)

# Compute-chip frame & pins inside the card
for px in (462, 512, 562):
    d.rounded_rectangle((s(px - 9), s(236), s(px + 9), s(266)), s(5), fill=ORANGE)
    d.rounded_rectangle((s(px - 9), s(392), s(px + 9), s(422)), s(5), fill=ORANGE)
for py in (288, 329, 370):
    d.rounded_rectangle((s(398), s(py - 9), s(428), s(py + 9)), s(5), fill=ORANGE)
    d.rounded_rectangle((s(596), s(py - 9), s(626), s(py + 9)), s(5), fill=ORANGE)
d.rounded_rectangle((s(426), s(260), s(598), s(398)), s(26), fill=DARK, outline=ORANGE, width=s(14))
d.rounded_rectangle((s(472), s(296), s(552), s(362)), s(12), fill=ORANGE)
d.ellipse((s(496), s(313), s(528), s(345)), fill=GOLD)

# Two arrows: jobs go up (green), results come down (warm gold) — same geometry as Euler Relay.app.
d.rounded_rectangle((s(432), s(532), s(460), s(632)), s(6), fill=GREEN)
d.polygon([(s(398), s(548)), (s(494), s(548)), (s(446), s(492))], fill=GREEN)

d.rounded_rectangle((s(564), s(496), s(592), s(592)), s(6), fill=GOLD)
d.polygon([(s(530), s(580)), (s(626), s(580)), (s(578), s(636))], fill=GOLD)

# Laptop at the bottom — identical silhouette to Euler Relay.app.
d.rounded_rectangle((s(352), s(664), s(672), s(826)), s(24), fill=WHITE)
d.rounded_rectangle((s(374), s(686), s(650), s(808)), s(10), fill=DARK)
d.rounded_rectangle((s(292), s(826), s(732), s(858)), s(16), fill=WHITE)

icon = img.resize((1024, 1024), Image.LANCZOS)
icon.save(out / "icon-1024.png")
iconset = out / "icon.iconset"
iconset.mkdir(exist_ok=True)
for size in (16, 32, 128, 256, 512):
    icon.resize((size, size), Image.LANCZOS).save(iconset / f"icon_{size}x{size}.png")
    icon.resize((size * 2, size * 2), Image.LANCZOS).save(iconset / f"icon_{size}x{size}@2x.png")
