"""Draw joda's logo, and write every file of it: python3 brand/make_brand.py

The O is for Object: a hexagon like the Dashboard's, inside the corners of a detection Box. On its
own it is the icon. Every shape is drawn here, so no font is needed. The SVGs need only Python; the
PNGs and favicon.ico also need Google Chrome and ImageMagick (`convert`), and are skipped without.
"""

import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from math import acos, cos, hypot, radians, sin, tan
from pathlib import Path

BRAND = Path(__file__).resolve().parent
REPO = BRAND.parent

# The Dashboard's Pool, Annotations and Models (frontend/src/styles.css)
PINK, ROSE, RED = "#ff7ab8", "#ff4d8f", "#ff2e3c"
WHITE, BLACK = "#fff", "#000"

# The letters are strokes whose centre lines run from y = 0 to y = 100
STROKE = 20.24
HALF = STROKE / 2
ROUND = 17.5  # the radius of a corner
SIDE = 100 / 3**0.5  # a side of the O's hexagon
# The J and the O slant as a regular hexagon does; the D and the A a little steeper, so the A is not too wide.
J_SLANT, O_SLANT, D_SLANT, A_SLANT = 60, 60, 62.5, 65
BOX_STROKE, BOX_ARM, BOX_GAP, BOX_HALF_HEIGHT = 13.1, 28.57, 28.57, 78.57
LETTER_GAP = 13

Point = tuple[float, float]


def slope(angle: float) -> float:
    return tan(radians(angle))


def across(angle: float) -> float:
    """Half the stroke's width, measured level, when the stroke slants at this angle."""
    return HALF / sin(radians(angle))


def rounded(points: Sequence[tuple[float, float]], closed: bool = False) -> str:
    """A path through the points with round corners; a pointed corner is rounded less."""
    parts: list[str] = []
    last = len(points) - 1
    for i, (x, y) in enumerate(points):
        command = "L" if parts else "M"
        if not closed and i in (0, last):
            parts.append(f"{command}{x:.2f} {y:.2f}")
            continue
        before, after = points[i - 1], points[(i + 1) % len(points)]
        ux, uy = before[0] - x, before[1] - y
        vx, vy = after[0] - x, after[1] - y
        u, v = hypot(ux, uy), hypot(vx, vy)
        angle = acos((ux * vx + uy * vy) / u / v)
        radius = ROUND * 0.4 if angle < 1.2 else ROUND
        cut = radius / tan(angle / 2)
        sweep = int(ux * vy - uy * vx < 0)
        parts.append(
            f"{command}{x + ux / u * cut:.2f} {y + uy / u * cut:.2f}"
            f"A{radius:.2f} {radius:.2f} 0 0 {sweep} {x + vx / v * cut:.2f} {y + vy / v * cut:.2f}"
        )
    return "".join(parts) + ("Z" if closed else "")


def square_start(corner: Point, points: list[Point], start: Point) -> str:
    """A path from start, round a square corner, and on through the points."""
    return f"M{start[0]:g} {start[1]:g}" + rounded([corner, *points]).replace("M", "L", 1)


def box_half_width() -> float:
    point = ROUND * (1 / sin(radians(O_SLANT)) - 1)  # what rounding takes off the hexagon's side points
    return SIDE / 2 + 50 / slope(O_SLANT) - point + BOX_GAP


def gradient(half_width: float, half_height: float) -> str:
    return (
        f'<linearGradient id="joda-box" gradientUnits="userSpaceOnUse" x1="{-half_width:.2f}" y1="{-half_height:.2f}"'
        f' x2="{half_width:.2f}" y2="{half_height:.2f}"><stop stop-color="{PINK}"/>'
        f'<stop offset=".5" stop-color="{ROSE}"/><stop offset="1" stop-color="{RED}"/></linearGradient>'
    )


def corners(half_width: float, half_height: float, arm: float, stroke: float, colour: str) -> str:
    path = "".join(
        f"M{sx * half_width:.2f} {sy * (half_height - arm):.2f}V{sy * half_height:.2f}H{sx * (half_width - arm):.2f}"
        for sx in (-1, 1)
        for sy in (-1, 1)
    )
    return f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="{stroke}"/>'


def mark(ink: str, plain: bool = False) -> str:
    """The O in its Box, around (0, 0). Plain: the Box in the O's own colour."""
    reach = 50 / slope(O_SLANT)
    half = SIDE / 2
    hexagon = [(-half - reach, 0), (-half, -50), (half, -50), (half + reach, 0), (half, 50), (-half, 50)]
    return (
        ("" if plain else f"<defs>{gradient(81, 76)}</defs>")
        + f'<path d="{rounded(hexagon, closed=True)}" fill="none" stroke="{ink}" stroke-width="{STROKE}"/>'
        + corners(box_half_width(), BOX_HALF_HEIGHT, BOX_ARM, BOX_STROKE, ink if plain else "url(#joda-box)")
    )


def small_mark() -> str:
    """The mark for a browser tab: thicker, with the Box further out."""
    reach, half = 47.6 / slope(O_SLANT), 47.6 / 3**0.5
    hexagon = [(-half - reach, 0), (-half, -47.6), (half, -47.6), (half + reach, 0), (half, 47.6), (-half, 47.6)]
    return (
        f"<defs>{gradient(100, 100)}</defs>"
        f'<path d="{rounded(hexagon, closed=True)}" fill="none" stroke="{WHITE}" stroke-width="28.57"/>'
        + corners(92.86, 92.86, 35.71, 22.62, "url(#joda-box)")
    )


def wordmark(ink: str, plain: bool = False) -> tuple[float, float, str]:
    """JODA: its left edge, its right edge and the drawing."""
    # J: a bar cut at the slant, a stem, and a hook cut level
    stem, hook_top, bar_tip = 46, 74, -8
    run = slope(J_SLANT)
    j = square_start(
        (stem, 0), [(stem, 72), (stem - 28 / run, 100), (2, 100), (2 - 56 / run, 44)], start=(bar_tip - 52, 0)
    )
    lean = HALF / run
    j_clip = (
        f'<path d="M{bar_tip - lean:.2f} {-HALF}L{bar_tip + lean:.2f} {HALF}V30H90V-30H{bar_tip - lean:.2f}Z"/>'
        f'<path d="M20 29H90V130H-90V{hook_top}H20Z"/>'
    )
    left = 2 - (100 - hook_top) / run - across(J_SLANT)

    box = box_half_width() + BOX_STROKE / 2
    o_centre = stem + HALF + LETTER_GAP + box

    d_left = o_centre + box + LETTER_GAP + HALF
    d = square_start((0, 0), [(56, 0), (56 + 50 / slope(D_SLANT), 50), (56, 100), (0, 100)], start=(0, 0)) + "Z"

    # A: its tip is raised by what rounding takes off, and its feet are cut level
    rise = slope(A_SLANT)
    tip = -ROUND * 0.4 * (1 / cos(radians(A_SLANT)) - 1)

    def spread(y: float) -> float:
        return (y - tip) / rise

    middle = spread(110) + across(A_SLANT)
    a = rounded([(middle - spread(130), 130), (middle, tip), (middle + spread(130), 130)])
    bar = f"M{middle - spread(72):.2f} 72H{middle + spread(72):.2f}"

    def space(y: int) -> float:
        d_edge = 56 + min(y, 100 - y) / slope(D_SLANT) + across(D_SLANT)
        return middle - spread(y) - across(A_SLANT) - d_edge

    a_left = d_left + 30 - min(space(y) for y in range(101))
    right = a_left + middle + spread(100 + HALF) + across(A_SLANT)
    drawing = (
        f'<defs><clipPath id="joda-j">{j_clip}</clipPath>'
        f'<clipPath id="joda-a"><path d="M-60 -30H260V{100 + HALF}H-60Z"/></clipPath></defs>'
        f'<g fill="none" stroke="{ink}" stroke-width="{STROKE}"><path clip-path="url(#joda-j)" d="{j}"/>'
        f'<path transform="translate({d_left:.2f} 0)" d="{d}"/>'
        f'<g transform="translate({a_left:.2f} 0)" clip-path="url(#joda-a)"><path d="{a}"/><path d="{bar}"/></g></g>'
        f'<g transform="translate({o_centre:.2f} 50)">{mark(ink, plain)}</g>'
    )
    return left, right, drawing


def svg(width: float, height: float, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:g}" height="{height:g}" '
        f'viewBox="0 0 {width:g} {height:g}" role="img" aria-label="joda">\n  <title>joda</title>\n  {body}\n</svg>\n'
    )


def wordmark_svg(ink: str, plain: bool = False) -> str:
    left, right, drawing = wordmark(ink, plain)
    margin = 8
    top = BOX_HALF_HEIGHT + BOX_STROKE / 2 + margin
    move = f"translate({margin - left:.2f} {top - 50:.2f})"
    return svg(round(right - left + 2 * margin), round(2 * top), f'<g transform="{move}">{drawing}</g>')


def mark_svg(ink: str, plain: bool = False) -> str:
    return svg(200, 200, f'<g transform="translate(100 100)">{mark(ink, plain)}</g>')


def tile_svg(drawing: str, corner: float) -> str:
    """A black tile with the mark on it; corner is the tile's own radius, out of 100."""
    scale = 0.42
    tile = f'<rect width="100" height="100" rx="{corner:g}"/>'
    body = f'{tile}<g transform="translate(50 50) scale({scale})">{drawing}</g>'
    return svg(100, 100, body)


def social_svg() -> str:
    left, right, drawing = wordmark(WHITE)
    scale = 1.6
    x, y = 640 - scale * (left + right) / 2, 320 - scale * 50
    body = f'<rect width="1280" height="640"/><g transform="translate({x:.2f} {y:.2f}) scale({scale})">{drawing}</g>'
    return svg(1280, 640, body)


def png(source: Path, target: Path, width: int, height: int, work: Path) -> None:
    """Draw an SVG in Chrome, at four times the size for small pictures, with nothing behind it."""
    zoom = 4 if max(width, height) < 600 else 1
    page, shot = work / "page.html", work / "shot.png"
    page.write_text(
        f'<style>body{{margin:0}}img{{display:block;width:{width * zoom}px;height:{height * zoom}px}}</style>'
        f'<img src="{source.as_uri()}">'
    )
    window = (max(width * zoom, 600), max(height * zoom, 600))
    subprocess.run(
        ["google-chrome", "--headless", f"--user-data-dir={work / 'chrome'}", "--hide-scrollbars",
         "--default-background-color=00000000", f"--screenshot={shot}", f"--window-size={window[0]},{window[1]}",
         page.as_uri()],
        check=True, capture_output=True,
    )  # fmt: skip
    subprocess.run(
        ["convert", str(shot), "-crop", f"{width * zoom}x{height * zoom}+0+0", "+repage",
         "-resize", f"{width}x{height}!", "-strip", "-depth", "8", str(target)],
        check=True,
    )  # fmt: skip


def main() -> None:
    drawings = {
        "wordmark-on-dark": wordmark_svg(WHITE),
        "wordmark-on-light": wordmark_svg(BLACK),
        "wordmark-white": wordmark_svg(WHITE, plain=True),
        "wordmark-black": wordmark_svg(BLACK, plain=True),
        "mark-on-dark": mark_svg(WHITE),
        "mark-on-light": mark_svg(BLACK),
        "mark-white": mark_svg(WHITE, plain=True),
        "mark-black": mark_svg(BLACK, plain=True),
        "icon": tile_svg(mark(WHITE), corner=22),
        "icon-square": tile_svg(mark(WHITE), corner=0),
        "favicon": tile_svg(small_mark(), corner=18),
        "social-preview": social_svg(),
    }
    for name, text in drawings.items():
        (BRAND / f"{name}.svg").write_text(text)
    # The pages are built from frontend/ alone, so it has its own copies: this, and the home screen's icon below
    (REPO / "frontend" / "src" / "favicon.svg").write_text(drawings["favicon"])

    if not (shutil.which("google-chrome") and shutil.which("convert")):
        print("Wrote the SVGs; the PNGs need google-chrome and convert")
        return
    pngs = BRAND / "png"
    pngs.mkdir(exist_ok=True)
    left, right, _ = wordmark(WHITE)
    wide = 1600
    tall = round(wide * 2 * (BOX_HALF_HEIGHT + BOX_STROKE / 2 + 8) / (right - left + 16))
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for name in ("wordmark-on-dark", "wordmark-on-light"):
            png(BRAND / f"{name}.svg", pngs / f"{name}.png", wide, tall, work)
        for name in ("mark-on-dark", "mark-on-light"):
            png(BRAND / f"{name}.svg", pngs / f"{name}.png", 512, 512, work)
        for size in (192, 512, 1024):
            png(BRAND / "icon.svg", pngs / f"icon-{size}.png", size, size, work)
        png(BRAND / "icon-square.svg", pngs / "apple-touch-icon.png", 180, 180, work)
        shutil.copyfile(pngs / "apple-touch-icon.png", REPO / "frontend" / "src" / "apple-touch-icon.png")
        png(BRAND / "social-preview.svg", pngs / "social-preview.png", 1280, 640, work)
        sizes = []
        for size in (16, 32, 48):
            png(BRAND / "favicon.svg", pngs / f"favicon-{size}.png", size, size, work)
            sizes.append(str(pngs / f"favicon-{size}.png"))
        subprocess.run(["convert", *sizes, str(BRAND / "favicon.ico")], check=True)
    print(f"Wrote the logo's files in {BRAND}")


if __name__ == "__main__":
    main()
