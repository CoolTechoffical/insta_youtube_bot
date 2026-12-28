"""Auto captions made on your own server (no outside AI); Pillow draws animated styles."""
import logging
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

log = logging.getLogger("captions")
STYLES = ["classic", "box", "love", "neon", "pop", "typewriter", "karaoke"]
PHRASES = {
    "couple": ["Two hearts, one story", "Better together, always", "My favourite place is with you", "Side by side"],
    "group": ["Together is our happy place", "The more, the merrier", "Memories made together", "Our people, our joy"],
    "single": ["That smile says it all", "A moment all your own", "Shine just as you are", "Simply you"],
    "blackwhite": ["Timeless memories", "Some moments never fade", "A story in black and white"],
    "night": ["Under the night sky", "Lights, love and late nights", "When the evening glows"],
    "sunset": ["Golden hour magic", "Where the sun says goodbye", "Painted in warm light"],
    "nature": ["Lost in the green", "Fresh air, full heart", "Where nature smiles"],
    "sky": ["Blue skies ahead", "Sky high happiness", "Open skies, open hearts"],
    "flowers": ["In full bloom", "Colours of love", "Soft petals, sweet moments"],
    "bright": ["Bright days, happy hearts", "Sunshine in every corner", "Light and lovely"],
    "other": ["A moment to remember", "Made of little joys", "Our beautiful story", "Forever in this frame"],
}

def describe(img, detector):
    """Our own photo reader: faces, light and colour. Runs locally."""
    small = cv2.resize(img, (320, max(1, int(320 * img.shape[0] / img.shape[1]))))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    faces = [] if detector is None or detector.empty() else detector.detectMultiScale(
        gray, 1.15, 5, minSize=(24, 24))
    colour = (sat > 70) & (val > 60)
    top = slice(0, small.shape[0] // 2)

    if len(faces) >= 3:
        return "group"
    if len(faces) == 2:
        return "couple"
    if len(faces) == 1:
        return "single"
    if sat.mean() < 30:
        return "blackwhite"
    if gray.mean() < 65:
        return "night"
    if ((hue[top] < 25) & colour[top]).mean() > 0.35:
        return "sunset"
    if ((hue > 35) & (hue < 85) & colour).mean() > 0.30:
        return "nature"
    if ((hue[top] > 90) & (hue[top] < 130) & colour[top]).mean() > 0.35:
        return "sky"
    if (((hue > 140) | (hue < 8)) & colour).mean() > 0.20:
        return "flowers"
    return "bright" if gray.mean() > 160 else "other"


def get_captions(paths, loader, stop, own=None):
    """One caption per image. A caption typed with the photo always wins."""
    detector = None
    if hasattr(cv2, "CascadeClassifier"):
        detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    out, used = [], {}
    for path in paths:
        if stop.is_set():
            out.append("")
            continue
        if own and own.get(path):
            out.append(own[path][:80])
            continue
        try:
            kind = describe(loader(path, 640), detector)
        except Exception as error:
            log.warning("caption skipped %s: %s", path, error)
            kind = "other"
        lines = PHRASES[kind]
        n = used.get(kind, 0)
        used[kind] = n + 1
        out.append(lines[n % len(lines)])
    return out


def _font(size):
    path = os.environ.get("CAPTION_FONT")
    for name in (path, "DejaVuSans-Bold.ttf"):
        if name:
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                pass
    return ImageFont.load_default(size)


def _layer(text, w, h, style, highlight=0):
    """Draw the caption once as a small RGBA strip."""
    size = max(20, min(w, h) // 16)
    font = _font(size)
    lines, line = [], []
    for word in text.split():
        if line and font.getlength(" ".join(line + [word])) > w * 0.86:
            lines.append(line)
            line = []
        line.append(word)
    lines.append(line)
    step = int(size * 1.35)
    im = Image.new("RGBA", (w, step * len(lines) + size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    count = 0
    for row, words in enumerate(lines):
        joined = " ".join(words)
        x, y = (w - font.getlength(joined)) / 2, size // 3 + row * step
        if style == "box":
            d.rounded_rectangle((x - 14, y - 6, w - x + 14, y + size + 10), 14, fill=(0, 0, 0, 165))
        if style == "neon":
            d.text((x, y), joined, font=font, fill=(255, 255, 255), stroke_width=4, stroke_fill=(255, 40, 160))
            continue
        if style == "karaoke":
            for word in words:
                color = (255, 220, 0) if count < highlight else (255, 255, 255)
                d.text((x, y), word, font=font, fill=color, stroke_width=3, stroke_fill=(0, 0, 0))
                x += font.getlength(word + " ")
                count += 1
            continue
        fill = {"love": (255, 215, 228), "pop": (255, 230, 40)}.get(style, (255, 255, 255))
        edge = (190, 30, 90) if style == "love" else (0, 0, 0)
        d.text((x, y), joined, font=font, fill=fill, stroke_width=3, stroke_fill=edge)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGBA2BGRA)


def _blend(frame, layer, y, alpha=1.0):
    h, w = frame.shape[:2]
    lh, lw = layer.shape[:2]
    x = (w - lw) // 2
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + lw), min(h, y + lh)
    if x1 <= x0 or y1 <= y0:
        return frame
    part = layer[y0 - y:y1 - y, x0 - x:x1 - x]
    a = (part[..., 3:].astype(np.uint16) * int(alpha * 256)) >> 8
    out = frame.copy()
    roi = out[y0:y1, x0:x1]
    out[y0:y1, x0:x1] = ((part[..., :3] * a + roi * (255 - a)) // 255).astype(np.uint8)
    return out


def animator(text, w, h, style, number):
    """Returns draw(frame, seconds_in_clip, clip_seconds)."""
    if style == "auto":
        style = STYLES[number % len(STYLES)]
    words = len(text.split())
    cache = {}

    def get(txt, mark=0):
        if (txt, mark) not in cache:
            cache.clear()
            cache[txt, mark] = _layer(txt, w, h, style, mark)
        return cache[txt, mark]

    full_height = _layer(text, w, h, style).shape[0]
    base_y = int(h * 0.84) - full_height

    def draw(frame, t, length):
        p = min(1.0, t / 0.5)
        if style == "typewriter":
            shown = max(1, int(len(text) * min(1.0, t / max(0.5, length * 0.5))))
            return _blend(frame, get(text[:shown]), base_y)
        if style == "karaoke":
            return _blend(frame, get(text, int(words * t / max(0.5, length * 0.8)) + 1), base_y)
        layer, y = get(text), base_y
        if style == "pop" and p < 1:
            k = 0.6 + 0.4 * p + 0.2 * np.sin(np.pi * p)
            layer = cv2.resize(layer, None, fx=k, fy=k)
        elif style in ("classic", "box", "love"):
            y += int((1 - p) * h * 0.05)
        return _blend(frame, layer, y, p)

    return draw
