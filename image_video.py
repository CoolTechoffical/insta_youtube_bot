"""Images (or a ZIP) + optional music -> edited MP4 (up to 20 min). Tuned for Render free."""
import asyncio
import gc
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

import captions
import cv2
import imageio_ffmpeg
import moderation
import numpy as np
from PIL import Image, ImageOps
from pyrogram import filters
from pyrogram.handlers import CallbackQueryHandler, MessageHandler
from pyrogram.types import InlineKeyboardButton as Btn, InlineKeyboardMarkup

log = logging.getLogger("image_video")
cv2.setNumThreads(1)

# ---------------- CONFIG ----------------
MAX_IMAGES = 300
MAX_ZIP_SIZE = 100 * 1024 * 1024
MAX_EXTRACTED_SIZE = 500 * 1024 * 1024
MAX_AUDIO_SIZE = 30 * 1024 * 1024
MAX_PIXELS = 40_000_000
MAX_VIDEO_DURATION = int(os.environ.get("IV_MAX_SECONDS", 1200))   # 20 minutes
LONG_VIDEO = 300      # above this: 480p, 15 fps, fastest preset
MAX_CLIP = 6.0        # longer videos repeat the images with new effects
MENU_AFTER = 8
AUTO_RENDER = 60
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUDIO_EXT = {".mp3", ".m4a", ".aac", ".wav", ".ogg", ".flac"}
WORK_DIR, OUTPUT_DIR = "image_video_work", "output"

sessions = {}
_render_slot = asyncio.Semaphore(1)   # one render at a time (512 MB RAM)

# option -> list of (value, label)
OPTIONS = {
    "mood": [("romantic", "❤️ Romantic"), ("rose", "🌹 Rose"), ("sunset", "🌇 Sunset love"),
             ("auto", "🤖 Auto"), ("mix", "💞 Auto+Love"), ("cinematic", "🎬 Cinema"),
             ("dreamy", "☁️ Dreamy"), ("golden", "🌅 Golden"), ("cool", "❄️ Cool"),
             ("vintage", "📼 Vintage"), ("vivid", "🌈 Vivid"), ("noir", "🖤 Noir"),
             ("energetic", "⚡ Energy"), ("calm", "🍃 Calm")],
    "effect": [("auto", "✨ Auto FX"), ("hearts", "💕 Hearts"), ("sparkle", "🌟 Sparkle"),
               ("bokeh", "🔮 Bokeh"), ("leak", "🔥 Light leak"), ("none", "No FX")],
    "caption": [("auto", "💬 All styles"), ("classic", "Classic"), ("box", "Box"), ("love", "Love"),
                ("neon", "Neon"), ("pop", "Pop"), ("typewriter", "Typing"), ("karaoke", "Karaoke"),
                ("off", "No text")],
    "shape": [("auto", "Auto shape"), ("16:9", "16:9"), ("9:16", "9:16"), ("1:1", "1:1")],
    "quality": [("480", "480p (fast)"), ("720", "720p (slow)")],
    "fps": [("15", "15 fps"), ("24", "24 fps"), ("30", "30 fps")],
    "length": [("auto", "Auto length"), ("30", "30s"), ("60", "1 min"), ("120", "2 min"),
               ("300", "5 min"), ("600", "10 min"), ("900", "15 min"), ("1200", "20 min")],
    "music": [("cut", "✂️ Cut song to video"), ("full", "🎵 Video = song length")],
    "start": [("0", "Song from 0:00"), ("15", "0:15"), ("30", "0:30"), ("60", "1:00")],
    "volume": [("50", "🔈 50%"), ("100", "🔉 100%"), ("150", "🔊 150%"), ("200", "📢 200%")],
}
DEFAULTS = {"mood": "romantic", "effect": "auto", "caption": "auto", "shape": "auto", "quality": "480", "fps": "24",
            "length": "auto", "music": "cut", "volume": "100", "start": "0"}

LOVE_T = ["heart", "dissolve", "blur", "zoomin", "circle", "flash", "push_left", "zoomout", "diamond"]
LOVE_M = ["in", "out", "tilt_in", "left", "pulse", "right", "tilt_out", "up"]
ALL_T = ["slide_left", "slide_right", "slide_up", "push_left", "wipe", "zoomin", "zoomout",
         "spin", "whip", "blinds", "diamond", "dissolve"]

# mood: (B,G,R gain), saturation, contrast, lift, vignette, grain, glow, transitions, motions, sec, effect
MOODS = {
    "romantic":  ((.95, .96, 1.14), 1.22, 1.03, 8, .28, 0, .28, LOVE_T, LOVE_M, 3.0, "hearts"),
    "rose":      ((1.03, .93, 1.15), 1.18, 1.0, 10, .25, 0, .32, LOVE_T, LOVE_M, 3.0, "bokeh"),
    "sunset":    ((.86, .99, 1.16), 1.28, 1.06, 4, .28, 0, .25, LOVE_T, LOVE_M, 3.0, "leak"),
    "cinematic": ((1.06, 1.0, 1.04), .95, 1.10, -4, .35, 4, .08, ["dissolve", "black", "wipe", "zoomin"], ["in", "out", "right"], 2.6, "leak"),
    "dreamy":    ((1.04, 1.0, 1.03), .95, .92, 16, .15, 0, .40, ["blur", "dissolve", "zoomout"], ["in", "up", "pulse"], 3.0, "bokeh"),
    "golden":    ((.88, 1.02, 1.12), 1.12, 1.03, 4, .22, 0, .18, ["dissolve", "wipe", "flash"], ["right", "out", "tilt_in"], 2.5, "sparkle"),
    "cool":      ((1.12, 1.01, .92), 1.0, 1.05, 0, .22, 0, .08, ["slide_left", "dissolve", "blinds"], ["left", "out"], 2.4, "none"),
    "vintage":   ((.88, 1.0, 1.08), .70, .93, 14, .45, 9, 0, ["black", "dissolve"], ["out", "right"], 2.7, "leak"),
    "vivid":     ((1.0, 1.02, 1.04), 1.35, 1.10, 0, .12, 0, 0, ALL_T, ["in", "left", "tilt_out"], 2.2, "sparkle"),
    "noir":      ((1.0, 1.0, 1.0), 0.0, 1.22, -8, .50, 7, 0, ["black", "dissolve"], ["in", "out"], 2.7, "none"),
    "energetic": ((1.02, 1.0, 1.05), 1.25, 1.12, 0, .15, 0, 0, ["flash", "whip", "spin", "glitch", "zoomin"], ["punch", "shake", "left", "right"], 1.4, "sparkle"),
    "calm":      ((1.02, 1.02, .98), .92, .96, 8, .15, 0, .10, ["dissolve"], ["left", "right", "up"], 3.2, "none"),
}


class Cancelled(Exception):
    pass


def natural_key(v):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", str(v))]


def smooth(t):
    return t * t * (3 - 2 * t)


# ---------------- IMAGE LOADING AND ANALYSIS ----------------
def load_image(path, limit=1600):
    with Image.open(path) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError("Image resolution too large.")
        im.draft("RGB", (limit, limit))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((limit, limit))
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def analyze(img, detector):
    small = cv2.resize(img, (320, max(1, int(320 * img.shape[0] / img.shape[1]))))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    faces = [] if detector is None or detector.empty() else detector.detectMultiScale(
        gray, 1.15, 5, minSize=(24, 24))
    focus, close = (0.5, 0.45), False
    if len(faces):
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        focus = ((x + w / 2) / small.shape[1], (y + h / 2) / small.shape[0])
        close = w * h / gray.size > 0.08
    return {"bright": gray.mean() / 255, "sat": hsv[..., 1].mean() / 255,
            "warm": (float(small[..., 2].mean()) - float(small[..., 0].mean())) / 255,
            "detail": cv2.Laplacian(gray, cv2.CV_32F).var(), "hist": hist,
            "focus": focus, "close": close, "portrait": img.shape[0] > img.shape[1]}


def guess_mood(s):
    if s["sat"] < 0.12:
        return "noir"
    if s["close"]:
        return "romantic"
    if s["bright"] < 0.30:
        return "cinematic"
    if s["warm"] > 0.12:
        return "golden"
    if s["warm"] < -0.05:
        return "cool"
    if s["sat"] > 0.50:
        return "vivid"
    if s["bright"] > 0.68:
        return "dreamy"
    return "calm" if s["detail"] < 200 else "cinematic"


def plan_moods(stats, choice):
    """Similar neighbouring images form one scene and share a mood."""
    if choice not in ("auto", "mix"):
        return [choice] * len(stats)
    scenes = [[0]]
    for i in range(1, len(stats)):
        if cv2.compareHist(stats[i - 1]["hist"], stats[i]["hist"], cv2.HISTCMP_CORREL) > 0.55:
            scenes[-1].append(i)
        else:
            scenes.append([i])
    moods = [""] * len(stats)
    for n, scene in enumerate(scenes):
        votes = [guess_mood(stats[i]) for i in scene]
        mood = max(set(votes), key=votes.count)
        if choice == "mix" and (n % 2 == 0 or any(stats[i]["close"] for i in scene)):
            mood = "romantic"
        for i in scene:
            moods[i] = mood
    return moods


# ---------------- LOOK AND MOTION ----------------
def fit_canvas(img, w, h):
    """Fill the frame; if too much would be cut, use a blurred background."""
    ih, iw = img.shape[:2]
    cover, contain = max(w / iw, h / ih), min(w / iw, h / ih)

    def fill():
        big = cv2.resize(img, (max(w, round(iw * cover)), max(h, round(ih * cover))))
        y, x = (big.shape[0] - h) // 2, (big.shape[1] - w) // 2
        return big[y:y + h, x:x + w].copy()

    if contain / cover > 0.72:
        return fill()
    bg = cv2.resize(cv2.GaussianBlur(cv2.resize(fill(), (w // 8, h // 8)), (0, 0), 4), (w, h))
    bg = cv2.convertScaleAbs(bg, alpha=0.6)
    fg = cv2.resize(img, (round(iw * contain), round(ih * contain)), interpolation=cv2.INTER_AREA)
    y, x = (h - fg.shape[0]) // 2, (w - fg.shape[1]) // 2
    bg[y:y + fg.shape[0], x:x + fg.shape[1]] = fg
    return bg


def balance(img):
    """Even out brightness and colour casts so every photo gets the same final look."""
    means = np.array(cv2.mean(img)[:3]) + 1
    gray = means.mean()
    gain = (1 + (gray / means - 1) * 0.5) * np.clip(1 + (118 / gray - 1) * 0.5, 0.85, 1.25)
    return cv2.multiply(img, (float(gain[0]), float(gain[1]), float(gain[2]), 0))


def grade(img, mood):
    """Colour, glow and vignette are applied once per clip to save CPU."""
    gain, sat, con, lift, vig, _, glow = MOODS[mood][:7]
    img = balance(img)
    gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    img = cv2.addWeighted(img, sat, gray, 1 - sat, 0)
    x = np.arange(256, dtype=np.float32)
    lut = np.dstack([np.clip(((x - 128) * con + 128 + lift) * g, 0, 255) for g in gain])
    img = cv2.LUT(img, lut.astype(np.uint8))
    h, w = img.shape[:2]
    if glow:
        soft = cv2.GaussianBlur(cv2.resize(img, (w // 4, h // 4)), (0, 0), 3)
        soft = cv2.resize(soft, (w, h))
        screen = 255 - cv2.multiply(255 - img, 255 - soft, scale=1 / 255)
        img = cv2.addWeighted(img, 1 - glow, screen, glow, 0)
    yy, xx = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
    mask = (1 - vig * np.clip((xx ** 2 + yy ** 2) / 2, 0, 1)).astype(np.float32)
    return cv2.multiply(img, cv2.merge([mask] * 3), dtype=cv2.CV_8U)


def warp(img, zoom, cx=0.5, cy=0.5, angle=0.0):
    h, w = img.shape[:2]
    if angle:   # zoom a little more so rotation shows no empty corners
        a = abs(math.radians(angle))
        zoom = max(zoom, math.cos(a) + math.sin(a) * max(w / h, h / w))
    half_w, half_h = w / (2 * zoom), h / (2 * zoom)
    x = min(max(cx * w, half_w), w - half_w)
    y = min(max(cy * h, half_h), h - half_h)
    m = cv2.getRotationMatrix2D((x, y), angle, zoom)
    m[0, 2] += w / 2 - x
    m[1, 2] += h / 2 - y
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def motion_frame(img, move, p, focus):
    """p runs 0..1."""
    e = smooth(p)
    fx, fy = (min(0.65, max(0.35, f)) for f in focus)
    zoom, cx, cy, angle = 1.10, 0.5, 0.5, 0.0
    if move in ("in", "tilt_in"):
        zoom, cx, cy = 1.0 + 0.18 * e, 0.5 + (fx - 0.5) * e, 0.5 + (fy - 0.5) * e
        angle = 2.0 * (1 - e) if move == "tilt_in" else 0.0
    elif move in ("out", "tilt_out"):
        zoom, cx, cy = 1.18 - 0.18 * e, fx + (0.5 - fx) * e, fy + (0.5 - fy) * e
        angle = -2.0 * e if move == "tilt_out" else 0.0
    elif move == "punch":
        zoom = 1.0 + 0.16 * (1 - (1 - p) ** 4)
    elif move == "pulse":
        zoom = 1.04 + 0.05 * abs(math.sin(p * math.pi * 3))
    elif move == "shake":
        zoom = 1.10
        cx += 0.015 * math.sin(p * 40) * (1 - p)
        cy += 0.015 * math.cos(p * 33) * (1 - p)
    elif move == "left":
        cx = 0.55 - 0.10 * e
    elif move == "right":
        cx = 0.45 + 0.10 * e
    elif move == "up":
        cy = 0.55 - 0.10 * e
    return warp(img, zoom, cx, cy, angle)


def heart_points(cx, cy, r):
    t = np.linspace(0, 2 * math.pi, 24)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    return np.stack((cx + x * r / 16, cy + y * r / 16), 1).astype(np.int32)


def transition(a, b, name, t):
    h, w = a.shape[:2]
    e = smooth(t)
    s, v = int(w * e), int(h * e)
    bump = math.sin(math.pi * t)
    mix = lambda: cv2.addWeighted(a, 1 - e, b, e, 0)
    if name in ("slide_left", "push_left"):
        out = np.hstack((a[:, s:], b[:, :s]))
        if name == "push_left":
            out = cv2.blur(out, (1 + 2 * int(8 * bump), 1))
        return out
    if name == "slide_right":
        return np.hstack((b[:, w - s:], a[:, :w - s]))
    if name == "slide_up":
        return np.vstack((a[v:], b[:v]))
    if name == "whip":
        out = np.hstack((a[:, s:], b[:, :s]))
        return cv2.blur(out, (1 + 2 * int(30 * bump), 1))
    if name == "wipe":
        out = a.copy()
        out[:, :s] = b[:, :s]
        return out
    if name == "blinds":
        out, band = a.copy(), max(1, h // 8)
        for y in range(0, h, band):
            n = int(band * e)
            out[y:y + n] = b[y:y + n]
        return out
    if name in ("circle", "heart", "diamond"):
        mask = np.zeros((h, w), np.uint8)
        full = math.hypot(w, h) / 2
        if name == "circle":
            cv2.circle(mask, (w // 2, h // 2), int(full * e) + 1, 255, -1)
        elif name == "heart":
            cv2.fillPoly(mask, [heart_points(w // 2, h // 2, full * 2.2 * e + 1)], 255)
        else:
            r = int((w + h) / 2 * e) + 1
            cv2.fillConvexPoly(mask, np.array([(w // 2, h // 2 - r), (w // 2 + r, h // 2),
                                               (w // 2, h // 2 + r), (w // 2 - r, h // 2)]), 255)
        return np.where(mask[..., None] > 0, b, a)
    if name == "black":
        return cv2.convertScaleAbs(a if t < .5 else b, alpha=abs(1 - 2 * t))
    if name == "flash":
        k = 1 - abs(1 - 2 * t)
        return cv2.addWeighted(a if t < .5 else b, 1 - k, np.full_like(a, 255), k, 0)
    if name == "blur":
        k = 1 + 2 * int(14 * bump)
        return cv2.blur(mix(), (k, k))
    if name == "zoomin":
        return cv2.addWeighted(warp(a, 1 + 0.6 * e), 1 - e, warp(b, 1.4 - 0.4 * e), e, 0)
    if name == "zoomout":
        return cv2.addWeighted(warp(a, 1.4 - 0.4 * (1 - e)), 1 - e, warp(b, 1 + 0.6 * (1 - e)), e, 0)
    if name == "spin":
        return warp(a, 1 + bump * .4, angle=40 * e) if t < .5 else warp(b, 1 + bump * .4, angle=-40 * (1 - e))
    if name == "glitch":
        out = (a if t < .5 else b).copy()
        out[..., 2] = np.roll(out[..., 2], int(18 * bump), axis=1)
        for y in range(int(t * 97) % 40, h, 70):
            out[y:y + 14] = np.roll(out[y:y + 14], int(30 * bump), axis=1)
        return out
    return mix()


# ---------------- ANIMATED OVERLAYS ----------------
def make_overlay(w, h):
    rng = np.random.default_rng(7)
    parts = rng.random((22, 4))          # x, y, size, speed
    small = (w // 8, h // 8)
    yy, xx = np.mgrid[0:small[1], 0:small[0]].astype(np.float32)

    def draw(frame, kind, sec):
        if kind == "none":
            return frame
        if kind == "leak":               # warm light drifting across the frame
            cx = small[0] * (0.5 + 0.6 * math.sin(sec * 0.5))
            d = ((xx - cx) ** 2 + (yy - small[1] * 0.2) ** 2) / (small[0] * 0.45) ** 2
            glow = np.clip(1 - d, 0, 1)
            layer = np.dstack((glow * 15, glow * 45, glow * 90)).astype(np.uint8)
            return cv2.add(frame, cv2.resize(layer, (w, h)))
        layer = np.zeros_like(frame)
        for n, (px, py, size, speed) in enumerate(parts):
            x = int((px + 0.02 * math.sin(sec * 2 + n)) * w)
            y = int(((py - sec * (0.04 + 0.08 * speed)) % 1.15 - 0.05) * h)
            r = max(3, int(min(w, h) * (0.008 + 0.022 * size)))
            if kind == "hearts":
                color = (120, 60, 200) if n % 2 else (90, 40, 170)
                cv2.fillPoly(layer, [heart_points(x, y, r)], color, cv2.LINE_AA)
            elif kind == "bokeh":
                cv2.circle(layer, (x, y), r * 2, (50, 35, 70), -1, cv2.LINE_AA)
            else:                        # sparkle: twinkling crosses
                x, y = int(px * w), int(py * h)
                k = max(0.0, math.sin(sec * (2 + 3 * speed) + n)) ** 4
                c, arm = (int(200 * k), int(230 * k), int(255 * k)), int(r * 1.5 * k)
                cv2.line(layer, (x - arm, y), (x + arm, y), c, 1, cv2.LINE_AA)
                cv2.line(layer, (x, y - arm), (x, y + arm), c, 1, cv2.LINE_AA)
        return cv2.add(frame, layer)

    return draw


# ---------------- RENDER ----------------
def audio_seconds(path):
    text = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", path],
                          capture_output=True, text=True, errors="ignore").stderr
    found = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    if not found:
        return 0.0
    h, m, sec = found.groups()
    return int(h) * 3600 + int(m) * 60 + float(sec)


def output_size(shape, quality, stats):
    short = int(quality)
    if shape == "auto":
        shape = "9:16" if sum(s["portrait"] for s in stats) > len(stats) / 2 else "16:9"
    long = {480: 854, 720: 1280}[short]
    return {"16:9": (long, short), "9:16": (short, long), "1:1": (short, short)}[shape]


def render_video(paths, settings, audio, out, progress, stop):
    detector = None
    if hasattr(cv2, "CascadeClassifier"):
        detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    valid, stats = [], []
    for path in paths:
        if stop.is_set():
            raise Cancelled()
        try:
            stats.append(analyze(load_image(path, 640), detector))
            valid.append(path)
        except Exception as error:
            log.warning("skip %s: %s", path, error)
    if not valid:
        raise ValueError("No valid images found.")

    moods = plan_moods(stats, settings["mood"])
    base_secs = [MOODS[m][9] for m in moods]
    wanted = sum(base_secs) if settings["length"] == "auto" else float(settings["length"])
    start = int(settings["start"])
    if audio:
        song = audio_seconds(audio)
        if start >= song:
            start = 0
        if settings["music"] == "full" and song:
            wanted = song - start
    wanted = max(1.0, min(wanted, MAX_VIDEO_DURATION))

    long_video = wanted > LONG_VIDEO
    fps = 15 if long_video else int(settings["fps"])
    w, h = output_size(settings["shape"], "480" if long_video else settings["quality"], stats)

    # clip list: repeat the images until no clip has to be longer than MAX_CLIP
    clips = list(range(len(valid)))
    if wanted / len(valid) > MAX_CLIP:
        need = math.ceil(wanted / 4.5)
        clips = [n % len(valid) for n in range(need)]
    secs = [base_secs[i] for i in clips]
    counts = [max(int(fps * 0.6), round(s * wanted / sum(secs) * fps)) for s in secs]
    total = sum(counts)
    duration = total / fps
    if duration > MAX_VIDEO_DURATION + 2:
        raise ValueError("Too many images for the time limit. Send fewer.")

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0"]
    if audio:
        cmd += ["-stream_loop", "-1", "-ss", str(start), "-i", audio, "-map", "0:v:0", "-map", "1:a:0",
                "-c:a", "aac", "-b:a", "128k", "-t", f"{duration:.3f}",
                "-af", f"volume={int(settings['volume']) / 100},alimiter=limit=0.95:level=0,"
                       f"afade=t=in:d=1,afade=t=out:st={max(0, duration - 2):.2f}:d=2"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast" if long_video else "veryfast",
            "-crf", "25" if long_video else "23", "-maxrate", "1500k" if long_video else "4000k",
            "-bufsize", "3000k" if long_video else "8000k", "-pix_fmt", "yuv420p",
            "-threads", "1", "-movflags", "+faststart", out]

    style = settings["caption"]
    texts = None if style == "off" else captions.get_captions(valid, load_image, stop, settings.get("own"))
    overlay = make_overlay(w, h)
    noise = np.random.default_rng(1)
    grain = [noise.normal(128, 1, (h, w)).astype(np.float32) - 128 for _ in range(4)]
    done, last, last_pct = 0, None, -2
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors)
        try:
            for n, i in enumerate(clips):
                mood = moods[i]
                trans, moves, strength = MOODS[mood][7], MOODS[mood][8], MOODS[mood][5]
                if long_video:
                    strength = 0         # grain makes encoding much slower
                effect = settings["effect"]
                if effect == "auto":
                    effect = MOODS[mood][10]
                base = grade(fit_canvas(load_image(valid[i]), w, h), mood)
                move = moves[n % len(moves)]
                if stats[i]["close"] and n < len(valid):
                    move = "in"
                name = trans[n % len(trans)]
                overlap = min(counts[n] // 3, int(fps * (0.3 if mood == "energetic" else 0.7)))
                write = captions.animator(texts[i], w, h, style, n) if texts else None
                frame = None
                for f in range(counts[n]):
                    if stop.is_set():
                        raise Cancelled()
                    frame = motion_frame(base, move, f / max(1, counts[n] - 1), stats[i]["focus"])
                    if strength:
                        g = (grain[f % 4] * strength).astype(np.int16)
                        frame = cv2.add(frame, cv2.merge([g, g, g]), dtype=cv2.CV_8U)
                    shown = frame
                    if last is not None and f < overlap:
                        shown = transition(last, frame, name, (f + 1) / (overlap + 1))
                    shown = overlay(shown, effect, done / fps)
                    if write:
                        shown = write(shown, f / fps, counts[n] / fps)
                    if done < fps // 2:
                        shown = cv2.convertScaleAbs(shown, alpha=done / (fps // 2))
                    if total - done <= fps // 2:
                        shown = cv2.convertScaleAbs(shown, alpha=(total - done - 1) / (fps // 2))
                    proc.stdin.write(np.ascontiguousarray(shown).tobytes())
                    done += 1
                    pct = done * 100 // total
                    if pct >= last_pct + 2:
                        last_pct = pct
                        progress(pct, n + 1, len(clips))
                last = frame
                del base
                if n % 10 == 9:
                    gc.collect()
            proc.stdin.close()
            if proc.wait() != 0:
                errors.seek(0)
                raise RuntimeError("Encoding failed: " + errors.read().decode(errors="ignore")[-300:])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    return duration, sorted(set(moods)), (w, h), fps


# ---------------- KEEP RENDER AWAKE ----------------
async def keep_awake():
    """Render free sleeps after 15 min without inbound traffic; ping ourselves while rendering."""
    url = os.environ.get("RENDER_EXTERNAL_URL")
    if not url:
        return
    while True:
        try:
            await asyncio.to_thread(lambda: urllib.request.urlopen(url, timeout=30).close())
        except Exception as error:
            log.warning("keep-awake ping failed: %s", error)
        await asyncio.sleep(240)


# ---------------- SESSION ----------------
def new_session(user_id, chat_id):
    os.makedirs(WORK_DIR, exist_ok=True)
    return {"work": tempfile.mkdtemp(prefix=f"{user_id}_", dir=WORK_DIR), "images": [],
            "zip": None, "audio": None, "chat": chat_id, "settings": dict(DEFAULTS),
            "state": "uploading", "menu": None, "last": time.monotonic(),
            "lock": asyncio.Lock(), "stop": threading.Event(), "watcher": None}


def close_session(user_id):
    s = sessions.pop(user_id, None)
    if s:
        task = s["watcher"]
        if task and task is not asyncio.current_task():
            task.cancel()
        shutil.rmtree(s["work"], ignore_errors=True)


def image_count(s):
    count = len(s["images"])
    if s["zip"]:
        with zipfile.ZipFile(s["zip"]) as z:
            count += sum(Path(i.filename).suffix.lower() in IMAGE_EXT for i in z.infolist())
    return count


def collect_paths(s):
    items, size = list(s["images"]), 0
    if s["zip"]:
        with zipfile.ZipFile(s["zip"]) as z:
            members = [i for i in z.infolist()
                       if not i.is_dir() and Path(i.filename).suffix.lower() in IMAGE_EXT]
            if len(members) > MAX_IMAGES:
                raise ValueError(f"Maximum {MAX_IMAGES} images.")
            for n, info in enumerate(sorted(members, key=lambda i: natural_key(i.filename))):
                size += info.file_size
                if size > MAX_EXTRACTED_SIZE:
                    raise ValueError("Extracted images exceed 500 MB.")
                # our own file name, so ZIP paths cannot escape the folder
                dest = os.path.join(s["work"], f"zip_{n:04d}{Path(info.filename).suffix.lower()}")
                with z.open(info) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                items.append((info.filename, dest))
    return [p for _, p in sorted(items, key=lambda i: natural_key(i[0]))][:MAX_IMAGES]


def keyboard(s):
    cur = s["settings"]

    def btn(key, value, label):
        return Btn(("✅ " if cur[key] == value else "") + label, callback_data=f"iv:{key}:{value}")

    rows = []
    for key, choices in OPTIONS.items():
        per_row = 3 if key in ("mood", "effect", "fps", "caption") else 4
        for n in range(0, len(choices), per_row):
            rows.append([btn(key, v, l) for v, l in choices[n:n + per_row]])
    rows.append([Btn("▶️ Create video", callback_data="iv:go:1"),
                 Btn("✖ Cancel", callback_data="iv:cancel:1")])
    return InlineKeyboardMarkup(rows)


def menu_text(s):
    music = "added ✅" if s["audio"] else "none (send an audio file to add it)"
    return (f"🎞️ **{image_count(s)} images ready**\n🎵 Music: {music}\n\n"
            "Choose options, or just tap **Create video**.\n"
            "Videos over 5 min use 480p 15 fps and can take hours.\n"
            f"Starts automatically after {AUTO_RENDER}s.")


async def show_menu(bot, s):
    text, markup = menu_text(s), keyboard(s)
    if s["menu"]:
        try:
            await s["menu"].delete()
        except Exception:
            pass
    s["menu"] = await bot.send_message(s["chat"], text, reply_markup=markup)


async def watch(bot, user_id):
    while (s := sessions.get(user_id)) and s["state"] != "rendering":
        await asyncio.sleep(1)
        if s["lock"].locked():
            s["last"] = time.monotonic()
            continue
        idle = time.monotonic() - s["last"]
        has_images = s["images"] or s["zip"]
        try:
            if s["state"] == "uploading" and has_images and idle >= MENU_AFTER:
                s["state"], s["last"] = "menu", time.monotonic()
                await show_menu(bot, s)
            elif s["state"] == "menu" and idle >= AUTO_RENDER:
                await start_render(bot, user_id)
            elif not has_images and idle >= 900:
                close_session(user_id)
        except Exception:
            log.exception("watcher failed")


async def start_render(bot, user_id):
    s = sessions.get(user_id)
    if not s or s["state"] == "rendering" or not (s["images"] or s["zip"]):
        return
    s["state"] = "rendering"
    cancel = InlineKeyboardMarkup([[Btn("✖ Cancel", callback_data="iv:cancel:1")]])
    out = os.path.join(s["work"], "video.mp4")
    status, awake = None, None
    try:
        status = await bot.send_message(s["chat"], "⏳ Waiting to render...", reply_markup=cancel)
        awake = asyncio.create_task(keep_awake())
        async with _render_slot:
            if s["stop"].is_set():
                raise Cancelled()
            await status.edit_text("🔍 Matching moods to your images...", reply_markup=cancel)
            paths = await asyncio.to_thread(collect_paths, s)
            state = {"p": (0, 0, len(paths))}
            task = asyncio.create_task(asyncio.to_thread(
                render_video, paths, s["settings"], s["audio"], out,
                lambda *p: state.update(p=p), s["stop"]))
            shown, began = 0, time.monotonic()
            while not task.done():
                await asyncio.wait([task], timeout=15)
                pct, cur, tot = state["p"]
                if pct > shown and not task.done():
                    shown = pct
                    left = int((time.monotonic() - began) * (100 - pct) / pct / 60) + 1
                    try:
                        await status.edit_text(
                            f"🎬 Rendering {pct}%\n📸 Clip {cur}/{tot}\n⏳ About {left} min left",
                            reply_markup=cancel)
                    except Exception:
                        pass
            duration, moods, (w, h), fps = await task
        sent = await bot.send_video(
            s["chat"], out, supports_streaming=True, width=w, height=h, duration=int(duration),
            caption=(f"🎬 **Your video is ready!**\n⏱️ {int(duration)}s · {w}×{h} · {fps} fps\n"
                     f"🎨 {', '.join(moods)}"))
        moderation.record(s["chat"], sent.id)
        await status.delete()
    except Cancelled:
        await status.edit_text("🛑 Cancelled.")
    except Exception as error:
        log.exception("render failed user=%s", user_id)
        if status:
            await status.edit_text(f"❌ Render failed: {str(error)[:500]}")
    finally:
        if awake:
            awake.cancel()
        close_session(user_id)


# ---------------- HANDLERS ----------------
def register_image_video_handlers(bot, skip_document=lambda user_id: False):

    async def add_file(message, kind, ext, size=0):
        user_id = message.from_user.id
        s = sessions.get(user_id)
        if not s:
            if kind == "audio":
                return  # not making a video: leave the audio for /acomp
            s = sessions[user_id] = new_session(user_id, message.chat.id)
            s["watcher"] = asyncio.create_task(watch(bot, user_id))
        if s["state"] == "rendering":
            return await message.reply("A video is rendering. Please wait.")
        limit = {"audio": MAX_AUDIO_SIZE, "zip": MAX_ZIP_SIZE}.get(kind, 20 * 1024 * 1024)
        if size > limit:
            return await message.reply(f"File too large (max {limit // 1048576} MB).")
        async with s["lock"]:
            if kind == "image" and len(s["images"]) >= MAX_IMAGES:
                return await message.reply(f"Maximum {MAX_IMAGES} images.")
            path = os.path.abspath(os.path.join(s["work"], f"{kind}_{message.id}{ext}"))
            try:
                if not await message.download(file_name=path):
                    raise RuntimeError("no file")
                if kind == "zip":
                    with zipfile.ZipFile(path):
                        pass
            except Exception:
                log.exception("download failed")
                return await message.reply("⚠️ Could not read that file, please resend.")
            if kind == "image":
                s["images"].append((f"{message.id:012d}{ext}", path))
                if message.caption:      # your own words for this photo
                    s["settings"].setdefault("own", {})[path] = message.caption.strip()
            else:
                s[kind] = path
            s["last"] = time.monotonic()
        if kind == "audio":
            await message.reply("🎵 Music added.")
        if s["state"] == "menu" and (s["images"] or s["zip"]):
            s["state"] = "uploading"   # menu is shown again with the new count

    async def on_photo(_, message):
        if message.from_user:
            await add_file(message, "image", ".jpg", message.photo.file_size or 0)

    async def on_audio(_, message):
        media = message.audio or message.voice
        if message.from_user and media:
            ext = Path(getattr(media, "file_name", None) or "a.ogg").suffix.lower()
            await add_file(message, "audio", ext if ext in AUDIO_EXT else ".ogg", media.file_size or 0)

    async def on_document(_, message):
        if not message.from_user or skip_document(message.from_user.id):
            return
        ext = Path(message.document.file_name or "").suffix.lower()
        kind = "zip" if ext == ".zip" else "audio" if ext in AUDIO_EXT else "image" if ext in IMAGE_EXT else None
        if kind:
            await add_file(message, kind, ext, message.document.file_size or 0)

    async def on_text(_, message):
        s = message.from_user and sessions.get(message.from_user.id)
        if not s:
            return
        text = message.text.strip().lower()
        if text in {"cancel", "stop"}:
            s["stop"].set()
            if s["state"] != "rendering":
                close_session(message.from_user.id)
                await message.reply("🛑 Cancelled.")
        elif text in {"done", "go", "render", "finish"}:
            asyncio.create_task(start_render(bot, message.from_user.id))
        elif s["state"] != "rendering":
            # typed suggestion, e.g. "rose hearts 9:16 1200s"
            changed = False
            for word in text.split():
                for key, choices in OPTIONS.items():
                    for value, _label in choices:
                        alias = {"fps": value + "fps", "quality": value + "p",
                                 "length": value + "s", "volume": value + "%"}.get(key, value)
                        if word == alias and value not in ("auto", "none"):
                            s["settings"][key], changed = value, True
            if changed:
                s["state"], s["last"] = "menu", time.monotonic()
                await show_menu(bot, s)

    async def on_button(_, query):
        user_id = query.from_user.id
        s = sessions.get(user_id)
        _, key, value = query.data.split(":", 2)
        if not s:
            return await query.answer("This menu has expired.")
        if key == "cancel":
            s["stop"].set()
            await query.answer("Cancelled")
            if s["state"] != "rendering":
                close_session(user_id)
                await query.message.edit_text("🛑 Cancelled.")
            return
        if s["state"] == "rendering":
            return await query.answer("Already rendering.")
        await query.answer()
        if key == "go":
            asyncio.create_task(start_render(bot, user_id))
        elif s["settings"].get(key) != value:
            s["settings"][key], s["last"] = value, time.monotonic()
            await query.message.edit_reply_markup(keyboard(s))

    os.makedirs(WORK_DIR, exist_ok=True)
    bot.add_handler(MessageHandler(on_photo, filters.photo), group=1)
    bot.add_handler(MessageHandler(on_audio, filters.audio | filters.voice), group=1)
    # group -1: checks the upscaler state before the upscaler handler changes it
    bot.add_handler(MessageHandler(on_document, filters.document), group=-1)
    bot.add_handler(MessageHandler(on_text, filters.text), group=1)
    bot.add_handler(CallbackQueryHandler(on_button, filters.regex(r"^iv:")), group=1)
    log.info("image_video handlers registered")

    # imported here, not at the top, to avoid a circular import
    from video_edit import register_video_edit_handlers
    register_video_edit_handlers(bot)
