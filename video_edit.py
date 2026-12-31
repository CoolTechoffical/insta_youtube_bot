"""/edit (reply to a video): scan scenes and highlights, cut, add effects, send back."""
import asyncio
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time

import captions
import cv2
import imageio_ffmpeg
import library
import moderation
import numpy as np
import romance
import scan
from PIL import Image, ImageDraw
from pyrogram import filters
from pyrogram.handlers import CallbackQueryHandler, MessageHandler
from pyrogram.types import InlineKeyboardButton as Btn, InlineKeyboardMarkup

from image_video import _render_slot, keep_awake

log = logging.getLogger("video_edit")
MAX_SIZE = 2000 * 1024 * 1024
MAX_SECONDS = 3600
WORK_DIR = "video_edit_work"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
sessions = {}

LOOKS = {
    "none": "",
    "romantic": "colorbalance=rs=.08:rm=.09:bm=.04,eq=saturation=1.25:brightness=.02",
    "rose": "colorbalance=rm=.1:bm=.08:gm=-.04,eq=saturation=1.15:brightness=.03",
    "mass": "eq=contrast=1.22:saturation=1.3,colorbalance=rs=.06:bs=.08,vignette",
    "cinematic": "eq=contrast=1.12:saturation=.92,colorbalance=bs=.08:rh=.05,vignette",
    "vintage": "eq=saturation=.7:contrast=.93:brightness=.03,colorbalance=rm=.08:bm=-.08,vignette",
    "noir": "hue=s=0,eq=contrast=1.2,vignette",
}
ON_OFF = lambda name: [("on", f"{name}: ON"), ("off", f"{name}: off")]
OPTIONS = {
    "mode": [("full", "🎞 Full video"), ("high", "⭐ Highlights only")],
    "amount": [("10", "Highlights 10%"), ("20", "20%"), ("30", "30%")],
    "quality": [("orig", "Original cut"), ("360", "360p"), ("480", "480p"), ("720", "720p")],
    "look": [("romantic", "❤️ Romantic"), ("rose", "🌹 Rose"), ("mass", "🔥 Mass"),
             ("cinematic", "🎬 Cinema"), ("vintage", "📼 Vintage"), ("noir", "🖤 Noir"),
             ("none", "No colour")],
    "intro": ON_OFF("Intro"),
    "outro": [("off", "No outro"), ("cuts", "⚡ Quick cuts"), ("frames", "🖼 Photo frames"),
              ("grid", "🔲 4 in 1"), ("reel", "🎞 200-photo reel"), ("wall", "🧱 200-photo wall")],
    "introstyle": [("teaser", "Teaser"), ("count", "3-2-1"), ("cinema", "Cinema bars")],
    "trans": [("mix", "🔀 Mix"), ("flash", "Flash"), ("spin", "Spin"), ("shake", "Shake"),
              ("punch", "Zoom in"), ("plain", "Plain")],
    "anim": [("slide", "Text slide"), ("bounce", "Bounce"), ("drop", "Drop"), ("side", "From side")],
    "tag": [("ribbon", "🎀 Ribbon tag"), ("live", "🔴 Dot tag"), ("bar", "▬ Lower bar")],
    "zoom": ON_OFF("Push zoom"),
    "slow": ON_OFF("Slow motion"),
    "hearts": ON_OFF("Hearts"),
    "mark": ON_OFF("Highlight badge"),
    "auto": ON_OFF("Auto captions"),
    "capstyle": [("box", "Box text"), ("classic", "Classic"), ("neon", "Neon"), ("love", "Love")],
    "fade": ON_OFF("Fades"),
}
PER_ROW = {"intro": 2, "zoom": 2, "slow": 2, "hearts": 2, "mark": 2, "auto": 2, "fade": 2}
DEFAULTS = {"introstyle": "teaser", "trans": "mix", "anim": "bounce", "tag": "ribbon",
            "mode": "full", "amount": "20", "quality": "480", "look": "romantic", "intro": "on",
            "outro": "frames", "zoom": "on", "slow": "off", "hearts": "on", "mark": "on",
            "auto": "off", "capstyle": "love", "fade": "on"}


OPTIONS = {
    "category": [
        ("romance", "❤️ Romance"),
        ("gaming", "🎮 Gaming"),
        ("action", "🔥 Action"),
        ("comedy", "😂 Comedy"),
        ("emotional", "🥺 Emotional"),
        ("dance", "💃 Dance"),
        ("custom", "✨ Custom"),
    ],
    "scene": [],        # buttons come from SCENE_LABELS for the chosen category
    **OPTIONS,
}
SCENE_LABELS = {
    "romance": ["Couple romantic moments", "Kissing", "Hugging", "Romantic dancing",
                "Couple cuddling", "Romantic bedroom scenes", "Affectionate interactions",
                "Romantic close-ups", "Interesting romantic moments"],
    "gaming": ["Headshots", "Kills", "Multi-kills", "Clutch moments", "Squad wipes",
               "Victory moments", "Funny gameplay", "Epic fights"],
    "action": ["Fight scenes", "Explosions", "Car chases", "Stunts"],
    "comedy": ["Funny reactions", "Funny dialogues", "Unexpected moments"],
    "emotional": ["Crying", "Emotional conversations", "Happy moments"],
    "dance": ["Solo dancing", "Couple dancing", "Group dancing"],
}
# closest measurable clue for each label above (same order); not true recognition
SCENE_HINTS = {
    "romance": ["two", "two", "two", "two_moving", "two", "calm", "smile", "face", "smile"],
    "gaming": ["sudden", "sudden", "loud", "loud", "loud", "loud", "sudden", "motion"],
    "action": ["motion", "sudden", "motion", "motion"],
    "comedy": ["smile", "face", "sudden"],
    "emotional": ["calm", "face", "smile"],
    "dance": ["solo_moving", "two_moving", "group_moving"],
}
OPTIONS["look"].insert(-1, ("suspense", "🌑 Dark"))
LOOKS["suspense"] = "eq=brightness=-.06:contrast=1.15:saturation=.75,colorbalance=bs=.1,vignette"

# effects applied when a category is chosen (every button can still be changed)
MOOD_EFFECTS = {
    "romance":   {"look": "romantic", "slow": "on", "zoom": "on", "fade": "on", "hearts": "on"},
    "gaming":    {"look": "mass", "slow": "off", "zoom": "on", "fade": "off", "hearts": "off"},
    "action":    {"look": "cinematic", "slow": "on", "zoom": "on", "fade": "off", "hearts": "off"},
    "comedy":    {"look": "none", "slow": "off", "zoom": "on", "fade": "off", "hearts": "off"},
    "emotional": {"look": "cinematic", "slow": "on", "zoom": "off", "fade": "on", "hearts": "off"},
    "dance":     {"look": "rose", "slow": "off", "zoom": "on", "fade": "on", "hearts": "off"},
}
# loud, sudden sound, movement, faces, smiles, warm colour, stillness, darkness
WEIGHTS = {
    "custom": (.35, .15, .20, .10, .20, .00, .00, .00),
    "romance":   (.10, .00, .00, .30, .30, .15, .15, .00),
    "action":    (.30, .20, .50, .00, .00, .00, .00, .00),
    "gaming":    (.35, .35, .30, .00, .00, .00, .00, .00),
    "comedy":    (.20, .30, .05, .10, .35, .00, .00, .00),
    "emotional": (.05, .00, .00, .45, .05, .10, .35, .00),
    "dance":     (.35, .05, .45, .15, .00, .00, .00, .00),
    "suspense":  (.05, .35, .00, .10, .00, .00, .20, .30),
}


DEFAULTS.update(category="romance", scene="all", **MOOD_EFFECTS["romance"])


def find_like(path, info, at, band, s):
    """Seconds where the screen looks like the example at time `at`."""
    w = 320
    h = max(2, int(w * info["h"] / info["w"]) // 2 * 2)

    def part(img):          # banner = upper middle of the screen
        return img[int(h * .12):int(h * .45), w // 4:w * 3 // 4] if band else img

    def read(extra):
        return [FFMPEG, "-loglevel", "error", *extra, "-f", "rawvideo", "-pix_fmt", "gray", "-"]

    first = subprocess.run(read(["-ss", f"{at:.2f}", "-i", path, "-frames:v", "1",
                                 "-vf", f"scale={w}:{h}"]), capture_output=True).stdout
    if len(first) < w * h:
        return []
    sample = part(np.frombuffer(first[:w * h], np.uint8).reshape(h, w))
    if sample.std() < 8:
        return []
    proc = subprocess.Popen(read(["-i", path, "-an", "-vf", f"fps=2,scale={w}:{h}"]),
                            stdout=subprocess.PIPE)
    frames = []
    try:
        while len(raw := proc.stdout.read(w * h)) == w * h:
            if s["stop"]:
                raise Cancelled()
            frames.append(part(np.frombuffer(raw, np.uint8).reshape(h, w)).copy())
    finally:
        proc.kill()
        proc.wait()
    if not frames:
        return []
    # for banners, remove what is always on screen so only the pop-up is compared
    usual = np.median(np.stack(frames[::max(1, len(frames) // 60)]), axis=0) if band else 0
    wanted = np.float32(sample - usual)
    if wanted.std() < 8:
        return []
    found = []
    for n, img in enumerate(frames):
        match = cv2.matchTemplate(np.float32(img - usual), wanted, cv2.TM_CCOEFF_NORMED)[0, 0]
        if match > (.6 if band else .75) and (not found or n / 2 - found[-1] >= 6):
            found.append(n / 2)
    return found


class Cancelled(Exception):
    pass


def clock(sec):
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


# ---------------- ANALYSIS ----------------
def probe(path):
    text = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True, errors="ignore").stderr
    length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    video = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", text)
    if not length or not video:
        raise ValueError("This file has no readable video.")
    h, m, s = length.groups()
    w, ht = int(video[1]), int(video[2])
    if re.search(r"(rotate\s*:\s*|rotation of )-?(90|270)", text):     # phone videos
        w, ht = ht, w
    return {"seconds": int(h) * 3600 + int(m) * 60 + float(s), "w": w, "h": ht,
            "audio": "Audio:" in text}


def cascade(name):
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    c = cv2.CascadeClassifier(cv2.data.haarcascades + name)
    return None if c.empty() else c


def look_at_video(path, info, s):
    """Sample frames: scene changes, movement, faces, smiles and warm colour."""
    total = info["seconds"]
    step = 1.0 if total <= 600 else 2.0
    w = 320
    h = max(2, int(w * info["h"] / info["w"]) // 2 * 2)
    skip = ["-skip_frame", "nokey"] if total > 600 else []
    proc = subprocess.Popen(
        [FFMPEG, "-loglevel", "error", *skip, "-i", path, "-an", "-vf",
         f"fps={1 / step},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE)
    face, smile = cascade("haarcascade_frontalface_default.xml"), cascade("haarcascade_smile.xml")
    rows, marks, last_gray, last_hist = [], [0.0], None, None
    try:
        while len(raw := proc.stdout.read(w * h * 3)) == w * h * 3:
            if s["stop"]:
                raise Cancelled()
            img = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist([cv2.cvtColor(img, cv2.COLOR_BGR2HSV)], [0, 1], None,
                                [16, 8], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            now = len(rows) * step
            motion = 0.0 if last_gray is None else float(cv2.absdiff(gray, last_gray).mean())
            if last_hist is not None and cv2.compareHist(last_hist, hist, cv2.HISTCMP_CORREL) < 0.55 \
                    and now - marks[-1] >= 5:
                marks.append(now)
            faces = [] if face is None else face.detectMultiScale(gray, 1.15, 5, minSize=(24, 24))
            smiles = 0
            for x, y, fw, fh in faces if smile is not None else []:
                mouth = gray[y + fh // 2:y + fh, x:x + fw]
                smiles += len(smile.detectMultiScale(mouth, 1.6, 18)) > 0
            warm = max(0.0, float(img[..., 2].mean()) - float(img[..., 0].mean())) / 80
            rows.append((motion, len(faces), smiles, min(warm, 1.0), 1 - float(gray.mean()) / 255))
            last_gray, last_hist = gray, hist
    finally:
        proc.kill()
        proc.wait()
    return np.array(rows or [(0, 0, 0, 0, 0)], np.float32), step, marks


def listen(path, info):
    """Loudness for every second."""
    if not info["audio"]:
        return np.zeros(int(info["seconds"]) + 1, np.float32)
    proc = subprocess.Popen([FFMPEG, "-loglevel", "error", "-i", path, "-vn", "-ac", "1",
                             "-ar", "8000", "-f", "s16le", "-"], stdout=subprocess.PIPE)
    out = []
    while chunk := proc.stdout.read(16000):
        a = np.frombuffer(chunk[:len(chunk) // 2 * 2], np.int16).astype(np.float32)
        out.append(float(np.sqrt(np.mean(a * a))) if a.size else 0)
    proc.wait()
    return np.array(out or [0], np.float32)


def scores(rows, step, sound, total, category, hint):
    """One score per second from sound and picture together."""
    n = max(1, int(total))

    def fit(x):
        x = np.interp(np.arange(n), np.arange(len(x)), x) if len(x) else np.zeros(n)
        return np.clip(x / (np.percentile(x, 95) + 1e-6), 0, 1)

    loud = fit(sound)
    jump = np.clip(np.diff(loud, prepend=loud[:1]), 0, 1)       # sudden cheer or beat
    pick = np.minimum((np.arange(n) / step).astype(int), len(rows) - 1)
    motion = fit(rows[:, 0]) if step == 1 else fit(rows[:, 0][pick])
    faces = np.clip(rows[pick, 1] / 2, 0, 1)
    smiles = np.clip(rows[pick, 2], 0, 1)
    signals = (loud, jump, motion, faces, smiles, rows[pick, 3], 1 - motion, rows[pick, 4])
    score = sum(weight * value for weight, value in zip(WEIGHTS[category], signals))
    people, moving = rows[pick, 1], motion > .5
    clues = {"two": people >= 2, "face": people >= 1, "smile": smiles > 0, "loud": loud > .7,
             "sudden": jump > .3, "motion": moving, "calm": (motion < .3) & (people >= 1),
             "solo_moving": (people == 1) & moving, "two_moving": (people == 2) & moving,
             "group_moving": (people >= 3) & moving}
    if hint in clues:
        score = score + clues[hint]         # chosen kind of moment comes first
    return np.convolve(score, np.ones(3) / 3, mode="same")[:n]


def pick_highlights(score, total, percent):
    """Best moments as 8-second clips, without overlap."""
    want = min(600.0, max(8.0, total * percent / 100))
    chosen, used = [], 0.0
    for i in np.argsort(-score, kind="stable"):
        a, b = max(0.0, float(i) - 3), min(total, float(i) + 5)
        if any(a < y and b > x for x, y, _ in chosen):
            continue
        chosen.append((a, b, float(score[i])))
        used += b - a
        if used >= want:
            break
    return sorted(chosen)


def highlights(s):
    cfg, total = s["settings"], s["info"]["seconds"]
    category, scene = cfg["category"], cfg["scene"]
    hint = None if scene == "all" else SCENE_HINTS[category][int(scene)]
    score = scores(s["rows"], s["step"], s["sound"], total, category, hint)
    for t in s.get("matches", []):          # your example moments go first
        if int(t) < len(score):
            score[int(t)] += 5
    return pick_highlights(score, total, int(cfg["amount"]))


def parse_cuts(text, total):
    """'cut 0:10-1:30, 5:00-6:00' -> [[10, 90], [300, 360]] (parts to KEEP)."""
    def secs(t):
        value = 0
        for part in t.split(":"):
            value = value * 60 + int(part)
        return value
    found = re.findall(r"(\d+(?::\d{1,2}){0,2})\s*(?:-|to)\s*(\d+(?::\d{1,2}){0,2})", text)
    ranges = [[float(secs(a)), float(min(secs(b), total))] for a, b in found]
    return [r for r in ranges if r[1] - r[0] >= 1]


def parse_caption(text, total):
    """'1:20 words' or '1:20-1:30 words' -> (start, end, words)."""
    found = re.match(r"(\d+(?::\d{1,2}){0,2})(?:\s*-\s*(\d+(?::\d{1,2}){0,2}))?\s+(.+)", text)
    if not found:
        return None

    def secs(t):
        value = 0
        for part in t.split(":"):
            value = value * 60 + int(part)
        return float(value)

    a = secs(found[1])
    b = secs(found[2]) if found[2] else a + 5
    return (a, min(b, total), found[3][:100]) if a < total and b > a else None


# ---------------- TEXT AND DECORATION ----------------
def text_png(path, text, W, H, style, size=0.07):
    f = captions._font(max(16, int(min(W, H) * size)))
    probe_draw = ImageDraw.Draw(Image.new("RGBA", (4, 4)))
    lines, line = [], ""
    for word in text.split():
        test = f"{line} {word}".strip()
        if line and probe_draw.textlength(test, font=f) > W * 0.82:
            lines.append(line)
            line = word
        else:
            line = test
    lines.append(line)
    lh = int(f.size * 1.35) if hasattr(f, "size") else 24
    img = Image.new("RGBA", (W, lh * len(lines) + 24))
    d = ImageDraw.Draw(img)
    fill, edge = {"neon": ((255, 255, 255), (255, 40, 180)), "love": ((255, 225, 235), (190, 20, 80)),
                  "box": ((255, 255, 255), (0, 0, 0))}.get(style, ((255, 255, 255), (0, 0, 0)))
    for i, t in enumerate(lines):
        width = d.textlength(t, font=f)
        x, y = (W - width) / 2, 12 + i * lh
        if style == "box":
            d.rounded_rectangle((x - 14, y - 4, x + width + 14, y + lh - 2), 10, fill=(0, 0, 0, 170))
        d.text((x, y), t, font=f, fill=fill, stroke_width=4 if style in ("neon", "love") else 2,
               stroke_fill=edge)
    img.save(path)


def hearts_png(path, W, H):
    """Twice the frame height, so it can float upward in a loop."""
    img = Image.new("RGBA", (W, H * 2))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(5)
    for x, y, size in rng.random((16, 3)):
        r = int(min(W, H) * (0.012 + 0.02 * size))
        x = int(x * W * 0.3) if size > 0.5 else int(W - x * W * 0.3)   # keep faces clear
        for base in (0, H):
            yy = int(y * H) + base
            d.ellipse((x - r, yy - r, x, yy), fill=(255, 70, 130, 170))
            d.ellipse((x, yy - r, x + r, yy), fill=(255, 70, 130, 170))
            d.polygon([(x - r, yy - r // 2), (x + r, yy - r // 2), (x, yy + r)], fill=(255, 70, 130, 170))
    img.save(path)


def moving(anim, y, H, start=0.0):
    """overlay position for text, animated after `start` seconds."""
    t = f"max(0\\,t-{start:.2f})"
    left = f"max(0\\,1-{t}*2.5)"
    if anim == "bounce":
        return f"x=0:y='{y}+{H // 5}*exp(-5*{t})*cos(14*{t})'"
    if anim == "drop":
        return f"x=0:y='{y}-({y}+{H // 5})*{left}'"
    if anim == "side":
        return f"x='-W*{left}':y={y}"
    return f"x=0:y='{y}+{left}*{H // 5}'"


def tag_png(path, style, W, H):
    """The HIGHLIGHTS tag in three designs."""
    size = max(14, int(min(W, H) * 0.05))
    f = captions._font(size)
    wide = int(ImageDraw.Draw(Image.new("RGBA", (4, 4))).textlength("HIGHLIGHTS", font=f))
    bw, bh = wide + size * 3, int(size * 1.9)
    img = Image.new("RGBA", (W if style == "bar" else bw, bh))
    d = ImageDraw.Draw(img)
    if style == "ribbon":
        d.polygon([(0, 0), (bw, 0), (bw - size, bh // 2), (bw, bh), (0, bh)], fill=(214, 30, 90, 235))
        d.text((size * .8, size * .35), "HIGHLIGHTS", font=f, fill="white")
    elif style == "live":
        d.rounded_rectangle((0, 0, bw - 1, bh - 1), bh // 2, fill=(0, 0, 0, 180))
        d.ellipse((size * .7, bh / 2 - size * .3, size * 1.3, bh / 2 + size * .3), fill=(255, 45, 45))
        d.text((size * 1.7, size * .35), "HIGHLIGHTS", font=f, fill="white")
    else:
        d.rectangle((0, 0, W, bh), fill=(0, 0, 0, 160))
        d.rectangle((0, 0, W, 4), fill=(255, 196, 0))
        d.text(((W - wide) / 2, size * .4), "HIGHLIGHTS", font=f, fill=(255, 214, 80))
    img.save(path)


def tag_position(style, W, H):
    slide = "min(1\\,t*3)"
    if style == "ribbon":
        return f"x='-w+w*{slide}':y={H // 14}"
    if style == "live":
        return f"x=W-w-{W // 30}:y='-h+(h+{H // 20})*{slide}'"
    return f"x=0:y='H-h*{slide}'"


def entry(kind, W, H):
    """Short animation at the start of a clip."""
    if kind == "flash":
        return ["fade=t=in:d=0.25:color=white"]
    if kind == "spin":
        return ["rotate=a='0.25*max(0\\,1-t*2.5)':c=black"]
    if kind == "shake":
        return [f"scale={W * 27 // 50 * 2}:{H * 27 // 50 * 2}",
                f"crop={W}:{H}:x='(iw-ow)/2*(1+sin(t*60)*max(0\\,1-t*2))':y=(ih-oh)/2"]
    if kind == "punch":
        grow = "(1+0.35*max(0\\,1-t*3))"
        return [f"scale=w='trunc({W}*{grow}/2)*2':h='trunc({H}*{grow}/2)*2':eval=frame",
                f"crop={W}:{H}:x='({W}*{grow}-{W})/2':y='({H}*{grow}-{H})/2'"]
    return []


# ---------------- RENDER ----------------
async def ffmpeg(args, s):
    if s["stop"]:
        raise Cancelled()
    with tempfile.TemporaryFile() as errors:
        proc = await asyncio.create_subprocess_exec(FFMPEG, "-y", "-loglevel", "error", *args,
                                                    stderr=errors)
        try:
            while proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), 2)
                except asyncio.TimeoutError:
                    if s["stop"]:
                        raise Cancelled()
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        if proc.returncode:
            errors.seek(0)
            raise RuntimeError(errors.read().decode(errors="ignore")[-300:])


def segments(ranges, marks, high):
    """Split at scene marks and highlight edges, never longer than 60 s."""
    out = []
    edges = sorted(set(marks) | {p for a, b, _ in high for p in (a, b)})
    for a, b in ranges:
        points = [a]
        for m in edges:
            if points[-1] + 2 <= m <= b - 2:
                points.append(m)
        points.append(b)
        for x, y in zip(points, points[1:]):
            while y - x > 63:
                out.append((x, x + 60))
                x += 60
            out.append((x, y))
    return out


def frame_size(cfg, info):
    q = min(int(cfg["quality"]), min(info["w"], info["h"]))
    k = q / min(info["w"], info["h"])
    return int(info["w"] * k) // 2 * 2, int(info["h"] * k) // 2 * 2


def fit(W, H):
    return (f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1")


async def encode(s, piece, inputs, graph, length, sound=None, af=None):
    """Every piece has the same size and codecs, so they join without re-encoding."""
    args = list(inputs)
    count = args.count("-i")
    if sound is None:
        args += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]
        sound = f"{count}:a:0"
    args += ["-filter_complex", graph, "-map", "[v]", "-map", sound]
    if af:
        args += ["-af", af]
    kbps = s["kbps"]
    args += ["-t", f"{length:.3f}", "-r", "24", "-c:v", "libx264", "-preset", "ultrafast",
             "-crf", "25", "-maxrate", f"{kbps}k", "-bufsize", f"{kbps * 2}k", "-pix_fmt", "yuv420p",
             "-threads", "1", "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", piece]
    await ffmpeg(args, s)


async def clip(s, piece, a, b, high, title=None, quick=False, move="plain"):
    """One part of the video with colour, motion, hearts, badge and captions."""
    cfg, info, src = s["settings"], s["info"], s["src"]
    W, H = s["size"]
    tagged = [] if title or quick else [
        (t, k) for t, k in s.get("tags", []) if t < b and t + romance.SECONDS > a]
    main = next((romance.TAGS[k] for t, k in tagged
                 if min(b, t + romance.SECONDS) - max(a, t) > (b - a) / 2), None)
    slow = 1.6 if not quick and (high and cfg["slow"] == "on" or main and main[3]) else 1.0
    length = (b - a) * slow
    chain = [fit(W, H)]
    look = main[2] if main else cfg["look"]
    if LOOKS[look]:
        chain.append(LOOKS[look])
    if main and main[3]:
        chain.append("gblur=sigma=0.5")                    # soft focus
    if slow != 1:
        chain.append(f"setpts={slow}*PTS")
    chain.append("fps=24")
    if cfg["zoom"] == "on" and (high or quick):          # push in
        grow = f"(1+0.12*min(t/{length:.2f}\\,1))"
        chain.append(f"scale=w='trunc({W}*{grow}/2)*2':h='trunc({H}*{grow}/2)*2':eval=frame,"
                     f"crop={W}:{H}:x='({W}*{grow}-{W})/2':y='({H}*{grow}-{H})/2'")
    chain += entry(move, W, H)
    if high and cfg["look"] == "mass" or quick:
        chain.append("fade=t=in:d=0.25:color=white")       # flash
    elif cfg["fade"] == "on" and length > 2:
        chain.append(f"fade=t=in:d=0.35,fade=t=out:st={length - 0.35:.2f}:d=0.35")

    inputs = ["-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", src]
    layers = []                                            # (png, overlay position)
    if cfg["hearts"] == "on" and (high or title):
        layers.append((s["hearts"], f"x=0:y='-mod(t*{H // 9}\\,{H})'"))
    if high and cfg["mark"] == "on" and not title:
        layers.append((s["badge"], tag_position(cfg["tag"], W, H)))
    words = list(s["texts"])
    for n, (t, key) in enumerate(tagged):
        t0, t1 = max(0, t - a) * slow, min(b - a, t + romance.SECONDS - a) * slow
        png = f"{piece}.tag{n}.png"
        layers.append((png, romance.overlay(png, romance.TAGS[key][1], W, H, t0, t1)))
        if not any(x < t + romance.SECONDS and y > t for x, y, _ in s["texts"]):
            words.append((t, t + romance.SECONDS, romance.TAGS[key][4]))
    if title:
        for n, (text, size, at) in enumerate(title):
            path = f"{piece}.title{n}.png"
            text_png(path, text, W, H, cfg["capstyle"], size)
            layers.append((path, moving(cfg["anim"], int(H * at), H, n * 0.3)
                           + f":enable='gte(t,{n * 0.3})'"))
    else:
        texts = [(x, y, t) for x, y, t in words if x < b and y > a]
        if not texts and high and cfg["auto"] == "on":
            frame = f"{piece}.jpg"
            await ffmpeg(["-ss", f"{(a + b) / 2:.2f}", "-i", src, "-frames:v", "1", frame], s)
            kind = captions.describe(cv2.imread(frame), cascade("haarcascade_frontalface_default.xml"))
            options = captions.PHRASES[kind]
            texts = [(a, b, options[int(a) % len(options)])]
        for n, (x, y, text) in enumerate(texts):
            path = f"{piece}.text{n}.png"
            text_png(path, text, W, H, cfg["capstyle"])
            t0, t1 = max(0, x - a) * slow, min(b - a, y - a) * slow
            layers.append((path, moving(cfg["anim"], int(H * .74), H, t0)
                           + f":enable='between(t,{t0:.2f},{t1:.2f})'"))
    graph, last = "[0:v]" + ",".join(chain) + "[v0]", "v0"
    for n, (png, where) in enumerate(layers, 1):
        inputs += ["-i", png]
        graph += f";[{last}][{n}:v]overlay={where}[v{n}]"
        last = f"v{n}"
    graph += f";[{last}]format=yuv420p[v]"
    sound = "0:a:0" if info["audio"] else None
    await encode(s, piece, inputs, graph, length, sound,
                 f"atempo={1 / slow:.4f}" if slow != 1 and sound else None)


async def intro_parts(s, best):
    """HIGHLIGHTS teaser from the best moments, with your intro text."""
    out = []
    cfg, (W, H) = s["settings"], s["size"]
    if cfg["introstyle"] == "count":
        for number in "321":
            png = os.path.join(s["work"], f"count_{number}.png")
            piece = os.path.join(s["work"], f"count_{number}.ts")
            text_png(png, number, W, H, cfg["capstyle"], 0.3)
            graph = f"[0:v][1:v]overlay={moving('bounce', '(H-h)/2', H)},format=yuv420p[v]"
            await encode(s, piece, ["-f", "lavfi", "-i", f"color=c=0x14060f:s={W}x{H}:r=24:d=0.8",
                                    "-i", png], graph, 0.8)
            out.append(piece)
    elif cfg["introstyle"] == "cinema":
        a, b, _ = best[0]
        bar = os.path.join(s["work"], "bar.png")
        title = os.path.join(s["work"], "cinema.png")
        piece = os.path.join(s["work"], "cinema.ts")
        length = min(3.0, b - a)
        Image.new("RGB", (W, H // 2), "black").save(bar)
        text_png(title, s["intro_text"] or "HIGHLIGHTS", W, H, cfg["capstyle"], 0.1)
        open_up = f"min(1\\,t/1.2)*{H * 3 // 8}"
        graph = (f"[0:v]{fit(W, H)},{LOOKS[cfg['look']] or 'null'},fps=24[a];"
                 f"[a][1:v]overlay=x=0:y='-{open_up}'[b];[b][2:v]overlay=x=0:y='H/2+{open_up}'[c];"
                 f"[c][3:v]overlay={moving(cfg['anim'], '(H-h)/2', H, 0.8)}:enable='gte(t,0.8)',"
                 f"format=yuv420p[v]")
        await encode(s, piece, ["-ss", f"{a:.3f}", "-t", f"{length:.3f}", "-i", s["src"],
                                "-i", bar, "-i", bar, "-i", title], graph, length)
        out.append(piece)
    for n, (a, b, _) in enumerate(best[:4]):
        mid = (a + b) / 2
        piece = os.path.join(s["work"], f"intro_{n}.ts")
        title = [("HIGHLIGHTS", 0.13, 0.33)]
        if n == 0 and s["intro_text"]:
            title = [(s["intro_text"], 0.1, 0.35), ("HIGHLIGHTS", 0.07, 0.62)]
        length = 3.0 if n == 0 else 1.6
        start = max(a, mid - length / 2)
        await clip(s, piece, start, min(s["info"]["seconds"], start + length), True, title, True)
        out.append(piece)
    return out


async def outro_parts(s, best):
    cfg, (W, H), src = s["settings"], s["size"], s["src"]
    kind, out = cfg["outro"], []
    times = [(a + b) / 2 for a, b, _ in best[:6]]
    colour = LOOKS[cfg["look"]] or "null"
    if kind == "cuts":
        for n, t in enumerate(times):
            piece = os.path.join(s["work"], f"outro_{n}.ts")
            end = min(s["info"]["seconds"], t + 0.8)
            await clip(s, piece, max(0, end - 0.8), end, True, [("BEST MOMENTS", 0.09, 0.72)], True)
            out.append(piece)
    elif kind == "frames":                         # freeze frames shown like photos
        for n, t in enumerate(times):
            still = os.path.join(s["work"], f"still_{n}.png")
            await ffmpeg(["-ss", f"{t:.2f}", "-i", src, "-frames:v", "1", still], s)
            piece = os.path.join(s["work"], f"outro_{n}.ts")
            iw, ih = int(W * .78) // 2 * 2, int(H * .78) // 2 * 2
            angle = 0.04 if n % 2 else -0.04
            graph = (f"[0:v]split[x][y];[x]{fit(W, H)},boxblur=12,eq=brightness=-.15[bg];"
                     f"[y]{fit(iw, ih)},{colour},pad=iw+20:ih+20:10:10:white,format=rgba,"
                     f"rotate={angle}:ow=rotw({angle}):oh=roth({angle}):c=none[fg];"
                     f"[bg][fg]overlay=x='(W-w)/2':y='(H-h)/2+max(0,1-t*3)*H',"
                     f"fps=24,format=yuv420p[v]")
            graph = graph.replace("max(0,1-t*3)", "max(0\\,1-t*3)")
            await encode(s, piece, ["-loop", "1", "-framerate", "24", "-t", "1.5", "-i", still], graph, 1.5)
            out.append(piece)
    elif kind == "grid":                           # four moments in one frame
        inputs, graph = [], ""
        four = (times * 4)[:4]
        for n, t in enumerate(four):
            inputs += ["-ss", f"{max(0, t - 2):.2f}", "-t", "5", "-i", src]
            graph += f"[{n}:v]{fit(W // 2, H // 2)},{colour},fps=24[g{n}];"
        graph += (f"[g0][g1][g2][g3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0,"
                  f"scale={W}:{H},format=yuv420p[v]")
        piece = os.path.join(s["work"], "outro_grid.ts")
        await encode(s, piece, inputs, graph, min(5.0, s["info"]["seconds"]))
        out.append(piece)
    if kind in ("reel", "wall"):
        out += await photo_outro(s, best, kind)
    if kind != "off":                              # closing words
        png, piece = os.path.join(s["work"], "end.png"), os.path.join(s["work"], "outro_end.ts")
        text_png(png, s["outro_text"] or "Thank you for watching", W, H, cfg["capstyle"], 0.09)
        graph = (f"[0:v][1:v]overlay=x=0:y='(H-h)/2+max(0\\,1-t)*H/4',"
                 f"fade=t=out:st=2.4:d=0.6,format=yuv420p[v]")
        await encode(s, piece, ["-f", "lavfi", "-i", f"color=c=0x14060f:s={W}x{H}:r=24:d=3",
                                "-i", png], graph, 3.0)
        out.append(piece)
    return out


async def photo_outro(s, best, kind):
    """Up to 200 still frames taken from the highlight moments."""
    W, H = s["size"]
    spans = [(a, b) for a, b, _ in sorted(best)]
    total = sum(b - a for a, b in spans)
    count = max(1, min(200, int(total * 4)))
    cols = 5 if W >= H else 4
    size = (W // 2 * 2, H) if kind == "reel" else (W // cols, H // (20 // cols))
    stills, t_in, span = [], 0.0, 0
    for n in range(count):
        want = (n + 0.5) * total / count
        while want > t_in + spans[span][1] - spans[span][0] and span < len(spans) - 1:
            t_in += spans[span][1] - spans[span][0]
            span += 1
        path = os.path.join(s["work"], f"photo_{n:03d}.jpg")
        await ffmpeg(["-ss", f"{spans[span][0] + want - t_in:.2f}", "-i", s["src"], "-frames:v", "1",
                      "-vf", fit(*size), path], s)
        if os.path.exists(path):
            stills.append(path)
    if not stills:
        return []
    colour = LOOKS[s["settings"]["look"]] or "null"
    if kind == "reel":                  # fast photo film with a white frame
        for n, path in enumerate(stills):
            os.replace(path, os.path.join(s["work"], f"reel_{n:03d}.jpg"))
        piece = os.path.join(s["work"], "outro_reel.ts")
        length = len(stills) * 0.125
        graph = (f"[0:v]{colour},drawbox=x=0:y=0:w=iw:h=ih:color=white:t={max(4, H // 40)},"
                 f"fps=24,format=yuv420p[v]")
        await encode(s, piece, ["-framerate", "8", "-i", os.path.join(s["work"], "reel_%03d.jpg")],
                     graph, length)
        return [piece]
    out = []
    for page in range(0, len(stills), 20):
        sheet = Image.new("RGB", (W, H), "white")
        for i, path in enumerate(stills[page:page + 20]):
            tile = Image.open(path).convert("RGB").resize((size[0] - 4, size[1] - 4))
            sheet.paste(tile, (i % cols * size[0] + 2, i // cols * size[1] + 2))
        png = os.path.join(s["work"], f"wall_{page}.png")
        sheet.save(png)
        piece = os.path.join(s["work"], f"outro_wall_{page}.ts")
        slide = "max(0\\,1-t*2.5)"
        where = [f"x='W*{slide}':y=0", f"x=0:y='H*{slide}'", f"x='-W*{slide}':y=0",
                 f"x=0:y='-H*{slide}'"][page // 20 % 4]
        graph = f"[0:v][1:v]overlay={where},format=yuv420p[v]"
        await encode(s, piece, ["-f", "lavfi", "-i", f"color=c=0x14060f:s={W}x{H}:r=24:d=1.6",
                                "-i", png], graph, 1.6)
        out.append(piece)
    return out


async def card(s, name, words):
    """A short title card between chapters."""
    W, H = s["size"]
    png = os.path.join(s["work"], f"{name}.png")
    piece = os.path.join(s["work"], f"{name}.ts")
    text_png(png, words, W, H, s["settings"]["capstyle"], 0.1)
    graph = f"[0:v][1:v]overlay={moving(s['settings']['anim'], '(H-h)/2', H)},format=yuv420p[v]"
    await encode(s, piece, ["-f", "lavfi", "-i", f"color=c=0x14060f:s={W}x{H}:r=24:d=1.8",
                            "-i", png], graph, 1.8)
    return piece


async def preview(s):
    """About 15 seconds at 360p, to check the style before the long render."""
    total = s["info"]["seconds"]
    if s["tags"]:
        at = min(t for t, _ in s["tags"])
    else:
        at = max(highlights(s), key=lambda h: h[2])[0]
    a = max(0.0, min(at - 3, total - 15))
    cfg = s["settings"]
    old = cfg["quality"]
    cfg["quality"] = "360"
    try:
        s["size"], s["kbps"] = frame_size(cfg, s["info"]), 800
        s["hearts"] = os.path.join(s["work"], "hearts.png")
        s["badge"] = os.path.join(s["work"], "badge.png")
        hearts_png(s["hearts"], *s["size"])
        tag_png(s["badge"], cfg["tag"], *s["size"])
        out = os.path.join(s["work"], "preview.ts")
        await clip(s, out, a, min(total, a + 15), True)
        mp4 = os.path.join(s["work"], "preview.mp4")
        await ffmpeg(["-i", out, "-c", "copy", "-movflags", "+faststart", mp4], s)
        return mp4
    finally:
        cfg["quality"] = old


def auto_romance(s):
    """Tags likely romantic moments by itself. Needs faces; never guesses a kiss type."""
    total, step, rows = s["info"]["seconds"], s["step"], s["rows"]
    score = scores(rows, step, s["sound"], total, "romance", None)
    own = [t for t, k in s["tags"] if not k.startswith("auto_")]
    found = []
    for a, b, _ in sorted(pick_highlights(score, total, 30), key=lambda h: -h[2]):
        part = rows[int(a / step):max(int(a / step) + 1, int(b / step))]
        if not len(part) or part[:, 1].max() < 1 or any(abs(a - t) < 8 for t in own):
            continue
        key = "auto_two" if part[:, 1].max() >= 2 else "auto_smile" if part[:, 2].max() else "auto_soft"
        found.append((min(a + 1, max(0.0, total - 2)), key))
        if len(found) == 20:
            break
    return sorted(found)


def tag_keyboard(at):
    buttons = [Btn(t[0], callback_data=f"vet:{int(at)}:{k}") for k, t in romance.TAGS.items()
               if not k.startswith("auto_")]
    return InlineKeyboardMarkup([buttons[i:i + 2] for i in range(0, len(buttons), 2)])


def seconds_of(text):
    if not re.fullmatch(r"\d+(:\d{1,2}){0,2}", text):
        return None
    value = 0
    for part in text.split(":"):
        value = value * 60 + int(part)
    return float(value)


async def render(s, progress):
    cfg, info, src = s["settings"], s["info"], s["src"]
    best = highlights(s)
    ranges = s["cuts"] or ([[a, b] for a, b, _ in best] if cfg["mode"] == "high"
                           else [[0.0, info["seconds"]]])
    fast = cfg["quality"] == "orig"          # copy only: no effects, intro or outro
    spans = [(t, t + romance.SECONDS, 0) for t, _ in s.get("tags", [])]
    spans += [(t, t, 0) for t, _ in s.get("chapters", [])]
    parts = [tuple(r) for r in ranges] if fast else segments(ranges, s["marks"], best + spans)
    seconds = sum(b - a for a, b in parts) * (1.15 if cfg["slow"] == "on" else 1) + 40
    s["kbps"] = min(2500, int(1800 * 8000 / seconds) - 128)     # stay below 2 GB
    marked = [(t, min(info["seconds"], t + 5), 99) for t, _ in s.get("tags", [])]
    ranked = marked + sorted(best, key=lambda h: -h[2])
    files = []
    if not fast:
        W, H = s["size"] = frame_size(cfg, info)
        s["hearts"] = os.path.join(s["work"], "hearts.png")
        s["badge"] = os.path.join(s["work"], "badge.png")
        hearts_png(s["hearts"], W, H)
        tag_png(s["badge"], cfg["tag"], W, H)
        if cfg["intro"] == "on":
            files += await intro_parts(s, ranked)
    waiting = sorted(s.get("chapters", []))
    for n, (a, b) in enumerate(parts):
        while not fast and waiting and waiting[0][0] < b - 1:
            files.append(await card(s, f"chapter_{len(waiting)}", waiting.pop(0)[1]))
        piece = os.path.join(s["work"], f"part_{n:04d}.ts")
        if fast:
            await ffmpeg(["-ss", f"{a:.3f}", "-i", src, "-t", f"{b - a:.3f}", "-map", "0:v:0",
                          "-map", "0:a:0?", "-c", "copy", piece], s)
        else:
            high = any(min(b, y) - max(a, x) > (b - a) / 2 for x, y, _ in best)
            moves = ["flash", "spin", "punch", "shake"]
            move = moves[n % 4] if cfg["trans"] == "mix" else cfg["trans"]
            await clip(s, piece, a, b, high, move=move if n else "plain")
        files.append(piece)
        await progress((n + 1) * 95 // len(parts))
    if not fast:
        files += await outro_parts(s, ranked)
    listing = os.path.join(s["work"], "parts.txt")
    with open(listing, "w") as f:
        f.writelines(f"file '{os.path.abspath(p)}'\n" for p in files)
    os.remove(src)           # free disk space before joining
    out = os.path.join(s["work"], "edited.mp4")
    await ffmpeg(["-f", "concat", "-safe", "0", "-i", listing, "-c", "copy",
                  "-movflags", "+faststart", out], s)
    for p in files:
        os.remove(p)
    if os.path.getsize(out) > MAX_SIZE:
        raise ValueError("Result is over 2 GB. Choose a lower quality or cut more.")
    return out


# ---------------- TELEGRAM ----------------
CANCEL = InlineKeyboardMarkup([[Btn("✖ Cancel", callback_data="ve:cancel:1")]])


def keyboard(s):
    rows = []
    for key, choices in OPTIONS.items():
        if key == "scene":
            labels = SCENE_LABELS.get(s["settings"]["category"])
            if not labels:
                continue
            choices = [("all", "All scenes")] + [(str(i), t) for i, t in enumerate(labels)]
        buttons = [Btn(("✅ " if s["settings"][key] == v else "") + label,
                       callback_data=f"ve:{key}:{v}") for v, label in choices]
        n = PER_ROW.get(key, 2 if key == "scene" else 4 if key in ("quality", "outro", "capstyle") else 3)
        rows += [buttons[i:i + n] for i in range(0, len(buttons), n)]
    merged = []
    for row in rows:
        if merged and len(row) == 2 and len(merged[-1]) == 2 and "ON" in "".join(
                b.text for b in row if isinstance(getattr(b, "text", None), str)):
            merged[-1] += row
        else:
            merged.append(row)
    rows = merged
    on = any(k.startswith("auto_") for _, k in s.get("tags", []))
    rows.append([Btn(("✅ " if on else "") + "✨ Auto Romance", callback_data="ve:auto:1")])
    rows.append([Btn("🔍 Scan start to end", callback_data="ve:scan:1")])
    rows.append([Btn("👁 15s preview", callback_data="ve:preview:1"),
                 Btn("💾 Save style", callback_data="ve:save:1")])
    rows.append([Btn("▶️ Create video", callback_data="ve:go:1"), CANCEL.inline_keyboard[0][0]])
    return InlineKeyboardMarkup(rows)


def report(s):
    info = s["info"]
    marks = ", ".join(clock(m) for m in s["marks"][:25])
    high = "\n".join(f"⭐ {clock(a)} – {clock(b)}" for a, b, _ in highlights(s)[:12])
    return (f"🎬 **Video checked**\n⏱ {clock(info['seconds'])} · {info['w']}×{info['h']}\n\n"
            f"**Scenes ({len(s['marks'])}):** {marks}\n\n**Highlights:**\n{high}\n\n"
            "**Send these as messages (optional):**\n"
            "`intro Anu & Arun`\n`outro Forever together`\n"
            "`caption 1:20 Our first dance`\n`caption 2:00-2:15 So happy`\n"
            "`cut 0:10-1:30, 5:00-6:00`\n"
            "`banner 12:40` finds the same game banner (kill, Booyah)\n"
            "`like 3:05` finds scenes that look the same\n"
            "Scene buttons are a closest guess (faces, smiles, sound, movement), "
            "not true recognition.\n"
            "Custom or game kills: use `banner` or `like`.\n"
            "`tag 1:20` shows kiss and romance labels\n"
            "`chapter 0:00 First meet` adds a title card\n"
            "Original cut has no effects, intro or outro.")


def close(user_id):
    s = sessions.pop(user_id, None)
    if s:
        shutil.rmtree(s["work"], ignore_errors=True)


async def expire(user_id, s):
    await asyncio.sleep(1800)
    if sessions.get(user_id) is s and s["state"] == "menu":
        close(user_id)


def register_video_edit_handlers(bot):
    shutil.rmtree(WORK_DIR, ignore_errors=True)     # leftovers from a restart
    os.makedirs(WORK_DIR, exist_ok=True)

    async def start(client, message, user_id, key, title, ref=None, url=None, size=0, media=None):
        if user_id in sessions:
            return await message.reply("Finish or cancel your current edit first.")
        if size > MAX_SIZE:
            return await message.reply("Maximum size is 2 GB.")
        free = shutil.disk_usage(WORK_DIR).free
        if free < max(size * 2.2, 300 * 1024 * 1024):
            return await message.reply(f"Not enough server disk space ({free // 1048576} MB free).")
        work = tempfile.mkdtemp(prefix=f"{user_id}_", dir=WORK_DIR)
        s = sessions[user_id] = {"work": work, "src": os.path.abspath(os.path.join(work, "input")),
                                 "settings": dict(DEFAULTS), "state": "busy", "stop": False,
                                 "cuts": None, "chat": message.chat.id,
                                 "texts": [], "intro_text": "", "outro_text": "",
                                 "tags": [], "chapters": []}
        saved = romance.load_style(user_id)
        s["settings"].update(saved.get("settings", {}))
        s["intro_text"], s["outro_text"] = saved.get("intro_text", ""), saved.get("outro_text", "")
        status = await message.reply("⏳ Preparing...", reply_markup=CANCEL)
        awake = asyncio.create_task(keep_awake())
        last = [time.monotonic()]

        async def downloading(done, total):
            if s["stop"]:
                client.stop_transmission()
            if total and time.monotonic() - last[0] > 10:
                last[0] = time.monotonic()
                await status.edit_text(f"⬇️ Downloading {done * 100 // total}%", reply_markup=CANCEL)

        try:
            await library.load(client)
            if os.path.exists(os.path.join(library.CACHE, key)) or (not media and not url):
                if await library.restore(client, user_id, key, s["src"], downloading):
                    await status.edit_text("📂 Found in history, no download needed.")
            elif url:
                await status.edit_text("⬇️ Downloading new video from the link...", reply_markup=CANCEL)
                await asyncio.to_thread(library.fetch_url, url, s["src"], s)
            else:
                await media.download(file_name=s["src"], progress=downloading)
            if s["stop"]:
                raise Cancelled()
            if not os.path.exists(s["src"]):
                raise RuntimeError("Download failed, please try again.")
            s["info"] = await asyncio.to_thread(probe, s["src"])
            if s["info"]["seconds"] > MAX_SECONDS + 5:
                raise ValueError("Maximum length is 1 hour.")
            await library.remember(client, user_id, key, s["src"], title, ref)
            async with _render_slot:
                await status.edit_text("🔍 Finding scenes and highlights...", reply_markup=CANCEL)
                s["rows"], s["step"], s["marks"] = await asyncio.to_thread(
                    look_at_video, s["src"], s["info"], s)
                s["sound"] = await asyncio.to_thread(listen, s["src"], s["info"])
            if s["stop"]:
                raise Cancelled()
            s["state"] = "menu"
            await status.edit_text(report(s), reply_markup=keyboard(s))
            s["expire"] = asyncio.create_task(expire(user_id, s))
        except Cancelled:
            close(user_id)
            await status.edit_text("🛑 Cancelled.")
        except Exception as error:
            log.exception("edit check failed")
            close(user_id)
            await status.edit_text("🛑 Cancelled." if s["stop"] else f"❌ {str(error)[:400]}")
        finally:
            awake.cancel()

    async def on_url(client, message):
        parts = message.text.split(maxsplit=1)
        if len(parts) < 2:
            return await message.reply("Send: /editurl https://...")
        url = parts[1].strip()
        await start(client, message, message.from_user.id, library.key_for(url), url, url=url)

    async def on_history(client, message):
        await library.load(client)
        items = library.mine(message.from_user.id)[:10]
        if not items:
            return await message.reply("No videos in history yet.")
        rows = [[Btn(f"✂️ {v['title'][-40:]}", callback_data=f"veh:{k}")] for k, v in items]
        await message.reply("Tap a video to edit it again:", reply_markup=InlineKeyboardMarkup(rows))

    async def on_pick(client, query):
        key = query.data.split(":", 1)[1]
        await library.load(client)
        item = library.get(query.from_user.id, key)
        if not item:
            return await query.answer("Not in your history.")
        await query.answer()
        await start(client, query.message, query.from_user.id, key, item["title"])

    async def on_edit(client, message):
        user_id = message.from_user.id
        target = message.reply_to_message
        media = target and (target.video or target.document)
        if not media or not (target.video or str(media.mime_type).startswith("video/")):
            return await message.reply("Reply to a video with /edit")
        title = getattr(media, "file_name", None) or f"Video {time.strftime('%d-%m %H:%M')}"
        await start(client, message, user_id, library.key_for(media.file_unique_id), title,
                    ref=(message.chat.id, target.id), size=media.file_size or 0, media=target)

    async def make(client, user_id, message):
        s = sessions[user_id]
        s["state"] = "busy"
        status = await message.reply("⏳ Waiting to render...", reply_markup=CANCEL)
        awake = asyncio.create_task(keep_awake())
        last = [0.0]

        async def progress(pct):
            if time.monotonic() - last[0] > 15:
                last[0] = time.monotonic()
                try:
                    await status.edit_text(f"🎬 Editing {pct}%", reply_markup=CANCEL)
                except Exception:
                    pass

        try:
            async with _render_slot:
                out = await render(s, progress)
            await status.edit_text("⬆️ Uploading...", reply_markup=CANCEL)
            info = await asyncio.to_thread(probe, out)

            async def uploading(done, total):
                if s["stop"]:
                    client.stop_transmission()

            sent = await client.send_video(
                s["chat"], out, caption="✅ Your edited video", supports_streaming=True,
                duration=int(info["seconds"]), width=info["w"], height=info["h"], progress=uploading)
            if not sent:
                raise Cancelled()
            moderation.record(s["chat"], sent.id)
            await status.delete()
        except Cancelled:
            await status.edit_text("🛑 Cancelled.")
        except Exception as error:
            log.exception("edit failed")
            await status.edit_text(f"❌ Edit failed: {str(error)[:400]}")
        finally:
            awake.cancel()
            close(user_id)

    async def run_scan(client, user_id, message):
        s = sessions[user_id]
        wait = await message.reply("🔍 Waiting to scan...", reply_markup=CANCEL)
        awake = asyncio.create_task(keep_awake())       # stops Render from sleeping
        found, note = [], ""

        async def show(text):
            try:
                await wait.edit_text(text, reply_markup=CANCEL)
            except Exception:
                pass

        try:
            async with _render_slot:
                await show("🔍 Scanning 0%")
                state, began = {"p": (0, 1)}, time.monotonic()
                job = asyncio.create_task(asyncio.to_thread(
                    scan.scan, s["src"], s["info"], lambda: s["stop"],
                    progress=lambda *p: state.update(p=p)))
                while not job.done():
                    await asyncio.wait([job], timeout=10)
                    done, total = state["p"]
                    if done and not job.done():
                        left = int((time.monotonic() - began) * (total - done) / done / 60) + 1
                        await show(f"🔍 Scanning {done * 100 // total}%\n⏳ About {left} min left")
                found = await job
                if s["stop"]:
                    raise Cancelled()
                for t, _ in found:
                    # marked automatically; your own label replaces it
                    if all(abs(g[0] - t) >= 8 for g in s["tags"]):
                        s["tags"].append((float(t), "auto_two"))
                for t, _ in found:
                    try:
                        photo = os.path.join(s["work"], f"moment_{t}.jpg")
                        await ffmpeg(["-ss", str(t), "-i", s["src"], "-frames:v", "1",
                                      "-vf", "scale=480:-2", photo], s)
                        await client.send_photo(
                            s["chat"], photo, caption=f"Moment at {clock(t)}. Choose a label:",
                            reply_markup=tag_keyboard(t))
                    except Cancelled:
                        raise
                    except Exception:
                        log.exception("could not send the picture for %s", t)
                        note = "\nSome pictures could not be sent."
        except Cancelled:
            close(user_id)
            return await show("🛑 Cancelled.")
        except Exception as error:
            log.exception("scan failed")
            s["state"] = "menu"
            return await message.reply(f"❌ Scan failed: {str(error)[:300]}", reply_markup=keyboard(s))
        finally:
            awake.cancel()
        s["state"] = "menu"
        if found:
            s["settings"]["intro"] = "on"               # highlights shown at the start
            if s["settings"]["quality"] == "orig":
                s["settings"]["quality"] = "480"
            times = ", ".join(clock(t) for t, _ in found)
            text = f"✅ Scan finished. Marked {len(found)}: {times}{note}"
        else:
            text = "✅ Scan finished. No two faces close together were found. You can use tag 1:20."
        await show("🔍 Scanning 100%")
        await message.reply(text, reply_markup=keyboard(s))

    async def on_words(_, message):
        s = message.from_user and sessions.get(message.from_user.id)
        if not s or s["state"] != "menu":
            return
        word, _sep, rest = message.text.strip().partition(" ")
        word, rest = word.lower(), rest.strip()
        total = s["info"]["seconds"]
        if word in ("tag", "chapter"):
            first, _sep, more = rest.partition(" ")
            at, more = seconds_of(first), more.strip()
            if at is None or at >= total or (word == "chapter" and not more):
                return await message.reply("Write it like: tag 1:20  or  chapter 0:00 First meet")
            if word == "chapter":
                s["chapters"].append((at, more[:60]))
            elif more.lower() in romance.TAGS:
                s["tags"] = [g for g in s["tags"]
                             if not (g[1].startswith("auto_") and abs(g[0] - at) < 8)]
                s["tags"].append((at, more.lower()))
            else:
                return await message.reply(f"Choose a label for {clock(at)}:", reply_markup=tag_keyboard(at))
            return await message.reply("✅ Added", reply_markup=keyboard(s))
        if word in ("banner", "like"):
            item = parse_caption(f"{rest} x", total)
            if not item:
                return await message.reply(f"Write it like: {word} 2:35")
            s["state"] = "busy"
            await message.reply("🔎 Searching the whole video...", reply_markup=CANCEL)
            try:
                async with _render_slot:
                    found = await asyncio.to_thread(
                        find_like, s["src"], s["info"], item[0], word == "banner", s)
            except Cancelled:
                close(message.from_user.id)
                return await message.reply("🛑 Cancelled.")
            s["state"] = "menu"
            if not found:
                return await message.reply("No matching moment found.", reply_markup=keyboard(s))
            s["matches"] = sorted(set(s.get("matches", []) + found))
            times = ", ".join(clock(t) for t in found[:30])
            return await message.reply(f"✅ Found {len(found)}: {times}", reply_markup=keyboard(s))
        if word == "cut":
            cuts = parse_cuts(rest, total)
            if not cuts:
                return await message.reply("Write it like: cut 0:10-1:30, 5:00-6:00")
            s["cuts"] = cuts
        elif word in ("intro", "outro") and rest:
            s[f"{word}_text"] = rest[:80]
            s["settings"][word] = "on" if word == "intro" else (
                s["settings"]["outro"] if s["settings"]["outro"] != "off" else "frames")
        else:
            item = parse_caption(rest, total)
            if word != "caption" or not item:
                return await message.reply("Write it like: caption 1:20 Our first dance")
            s["texts"].append(item)
        await message.reply("✅ Added", reply_markup=keyboard(s))

    async def on_button(client, query):
        user_id = query.from_user.id
        s = sessions.get(user_id)
        _, key, value = query.data.split(":", 2)
        if not s:
            return await query.answer("This menu has expired. Send /edit again.")
        if key == "cancel":
            s["stop"] = True
            await query.answer("Cancelled")
            if s["state"] == "menu":
                close(user_id)
                await query.message.edit_text("🛑 Cancelled.")
            return
        if s["state"] != "menu":
            return await query.answer("Already working.")
        await query.answer()
        if key == "auto":
            if any(k.startswith("auto_") for _, k in s["tags"]):
                s["tags"] = [g for g in s["tags"] if not g[1].startswith("auto_")]
                return await query.message.edit_reply_markup(keyboard(s))
            found = auto_romance(s)
            if not found:
                return await query.message.reply("No clear faces found, so nothing was tagged.")
            s["tags"] += found
            s["settings"].update(category="romance", scene="all", **MOOD_EFFECTS["romance"])
            if s["settings"]["quality"] == "orig":
                s["settings"]["quality"] = "480"
            await query.message.edit_reply_markup(keyboard(s))
            times = ", ".join(clock(t) for t, _ in found)
            return await query.message.reply(f"✨ Auto Romance added {len(found)} moments: {times}")
        if key == "scan":
            s["state"] = "busy"
            asyncio.create_task(run_scan(client, user_id, query.message))
            return
        if key == "save":
            romance.save_style(user_id, s)
            return await query.message.reply("💾 Saved. New videos will start with this style.")
        if key == "preview":
            s["state"] = "busy"
            wait = await query.message.reply("👁 Making a preview...", reply_markup=CANCEL)
            try:
                awake = asyncio.create_task(keep_awake())
                try:
                    async with _render_slot:
                        path = await preview(s)
                finally:
                    awake.cancel()
                await client.send_video(s["chat"], path, caption="👁 Preview")
                await wait.delete()
            except Cancelled:
                close(user_id)
                return await wait.edit_text("🛑 Cancelled.")
            except Exception as error:
                log.exception("preview failed")
                await wait.edit_text(f"❌ Preview failed: {str(error)[:300]}")
            s["state"], s["stop"] = "menu", False
            return
        if key == "go":
            s["state"] = "busy"
            asyncio.create_task(make(client, user_id, query.message))
        elif s["settings"][key] != value:
            s["settings"][key] = value
            if key == "category":
                s["settings"]["scene"] = "all"
                s["settings"].update(MOOD_EFFECTS.get(value, {}))
            if key == "mode":
                s["cuts"] = None
            await query.message.edit_reply_markup(keyboard(s))

    bot.add_handler(MessageHandler(on_edit, filters.command("edit")), group=2)
    bot.add_handler(MessageHandler(on_words, filters.regex(r"(?i)^\s*(cut|intro|outro|caption|banner|like|tag|chapter)\b")), group=3)
    bot.add_handler(CallbackQueryHandler(on_button, filters.regex(r"^ve:")), group=2)
    async def on_tag(_, query):
        s = sessions.get(query.from_user.id)
        _, at, key = query.data.split(":", 2)
        if not s or s["state"] != "menu" or key not in romance.TAGS:
            return await query.answer("Send /edit again, or wait for the current job.")
        s["tags"] = [g for g in s["tags"] if g[0] != float(at) and not (
            g[1].startswith("auto_") and abs(g[0] - float(at)) < 8)] + [(float(at), key)]
        await query.answer("Added")
        done = f"✅ {romance.TAGS[key][0]} at {clock(float(at))}"
        if query.message.photo:
            await query.message.edit_caption(done, reply_markup=tag_keyboard(float(at)))
        else:
            await query.message.edit_text(done, reply_markup=keyboard(s))

    bot.add_handler(CallbackQueryHandler(on_tag, filters.regex(r"^vet:")), group=2)
    bot.add_handler(MessageHandler(on_url, filters.command("editurl")), group=2)
    bot.add_handler(MessageHandler(on_history, filters.command("history")), group=2)
    bot.add_handler(CallbackQueryHandler(on_pick, filters.regex(r"^veh:")), group=2)
    log.info("video_edit handlers registered")
