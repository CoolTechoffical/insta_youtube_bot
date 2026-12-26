"""Images (or a ZIP) + optional music -> edited MP4. Tuned for small servers."""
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
import zipfile
from pathlib import Path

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
MAX_VIDEO_DURATION = int(os.environ.get("IV_MAX_SECONDS", 300))
MENU_AFTER = 8        # seconds of silence before showing the options
AUTO_RENDER = 60      # seconds of silence on the menu before rendering anyway
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUDIO_EXT = {".mp3", ".m4a", ".aac", ".wav", ".ogg", ".flac"}
WORK_DIR, OUTPUT_DIR = "image_video_work", "output"

sessions = {}
_render_slot = asyncio.Semaphore(1)   # one render at a time (512 MB RAM)

# option -> list of (value, label)
OPTIONS = {
    "mood": [("auto", "🤖 Auto"), ("mix", "💞 Auto + Romantic"), ("romantic", "❤️ Romantic"),
             ("cinematic", "🎬 Cinematic"), ("dreamy", "☁️ Dreamy"), ("golden", "🌅 Golden"),
             ("cool", "❄️ Cool"), ("vintage", "📼 Vintage"), ("vivid", "🌈 Vivid"),
             ("noir", "🖤 Noir"), ("energetic", "⚡ Energetic"), ("calm", "🍃 Calm")],
    "shape": [("auto", "Auto shape"), ("16:9", "16:9"), ("9:16", "9:16"), ("1:1", "1:1")],
    "quality": [("480", "480p (fast)"), ("720", "720p (slow)")],
    "fps": [("15", "15 fps"), ("24", "24 fps"), ("30", "30 fps")],
    "length": [("auto", "Auto length"), ("15", "15s"), ("30", "30s"), ("60", "60s"), ("120", "2 min")],
    "music": [("cut", "✂️ Cut song to video"), ("full", "🎵 Video = song length")],
    "start": [("0", "Song from 0:00"), ("15", "0:15"), ("30", "0:30"), ("60", "1:00")],
    "volume": [("50", "🔈 50%"), ("100", "🔉 100%"), ("150", "🔊 150%"), ("200", "📢 200%")],
}
DEFAULTS = {"mood": "auto", "shape": "auto", "quality": "480", "fps": "24", "length": "auto",
            "music": "cut", "volume": "100", "start": "0"}

# mood: (B,G,R gain), saturation, contrast, lift, vignette, grain, glow, transitions, motions, sec
MOODS = {
    "romantic":  ((.96, .99, 1.10), 1.05, .97, 8, .30, 0, .25, ["fade", "circle", "blur"], ["in", "left"], 2.6),
    "cinematic": ((1.06, 1.0, 1.04), .95, 1.10, -4, .35, 4, .08, ["fade", "black", "wipe"], ["in", "out", "right"], 2.4),
    "dreamy":    ((1.04, 1.0, 1.03), .95, .92, 16, .15, 0, .40, ["blur", "fade"], ["in", "up"], 2.8),
    "golden":    ((.88, 1.02, 1.12), 1.12, 1.03, 4, .22, 0, .18, ["fade", "wipe"], ["right", "out"], 2.3),
    "cool":      ((1.12, 1.01, .92), 1.0, 1.05, 0, .22, 0, .08, ["slide", "fade"], ["left", "out"], 2.2),
    "vintage":   ((.88, 1.0, 1.08), .70, .93, 14, .45, 9, 0, ["black", "fade"], ["out", "right"], 2.5),
    "vivid":     ((1.0, 1.02, 1.04), 1.35, 1.10, 0, .12, 0, 0, ["slide", "zoom", "wipe"], ["in", "left"], 1.8),
    "noir":      ((1.0, 1.0, 1.0), 0.0, 1.22, -8, .50, 7, 0, ["black", "fade"], ["in", "out"], 2.5),
    "energetic": ((1.02, 1.0, 1.05), 1.25, 1.12, 0, .15, 0, 0, ["flash", "zoom", "glitch", "slide"], ["punch", "left", "right"], 1.2),
    "calm":      ((1.02, 1.02, .98), .92, .96, 8, .15, 0, .10, ["fade"], ["left", "right", "up"], 3.0),
}


class Cancelled(Exception):
    pass


def natural_key(v):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", str(v))]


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
    faces = [] if detector.empty() else detector.detectMultiScale(gray, 1.15, 5, minSize=(24, 24))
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
        same = cv2.compareHist(stats[i - 1]["hist"], stats[i]["hist"], cv2.HISTCMP_CORREL) > 0.55
        if same:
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


def grade(img, mood):
    """Colour, glow and vignette are applied once per image to save CPU."""
    gain, sat, con, lift, vig, _, glow = MOODS[mood][:7]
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


def motion_frame(img, move, p, focus):
    """p runs 0..1. Sub-pixel warp keeps zoom and pan smooth."""
    h, w = img.shape[:2]
    e = p * p * (3 - 2 * p)
    fx, fy = (min(0.65, max(0.35, f)) for f in focus)
    zoom, cx, cy = 1.10, 0.5, 0.5
    if move == "in":
        zoom, cx, cy = 1.0 + 0.12 * e, 0.5 + (fx - 0.5) * e, 0.5 + (fy - 0.5) * e
    elif move == "out":
        zoom, cx, cy = 1.12 - 0.12 * e, fx + (0.5 - fx) * e, fy + (0.5 - fy) * e
    elif move == "punch":
        zoom = 1.0 + 0.14 * (1 - (1 - p) ** 4)
    elif move == "left":
        cx = 0.55 - 0.10 * e
    elif move == "right":
        cx = 0.45 + 0.10 * e
    elif move == "up":
        cy = 0.55 - 0.10 * e
    half_w, half_h = w / (2 * zoom), h / (2 * zoom)
    x = min(max(cx * w, half_w), w - half_w) - half_w
    y = min(max(cy * h, half_h), h - half_h) - half_h
    m = np.float32([[zoom, 0, -x * zoom], [0, zoom, -y * zoom]])
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def transition(a, b, name, t):
    h, w = a.shape[:2]
    mix = lambda: cv2.addWeighted(a, 1 - t, b, t, 0)
    s = int(w * t * t * (3 - 2 * t))
    if name == "slide":
        return np.hstack((a[:, s:], b[:, :s]))
    if name == "wipe":
        out = a.copy()
        out[:, :s] = b[:, :s]
        return out
    if name == "circle":
        mask = np.zeros((h, w), np.uint8)
        cv2.circle(mask, (w // 2, h // 2), int(math.hypot(w, h) / 2 * t) + 1, 255, -1)
        return np.where(mask[..., None] > 0, b, a)
    if name == "black":
        return cv2.convertScaleAbs(a if t < .5 else b, alpha=abs(1 - 2 * t))
    if name == "flash":
        k = 1 - abs(1 - 2 * t)
        return cv2.addWeighted(a if t < .5 else b, 1 - k, np.full_like(a, 255), k, 0)
    if name == "blur":
        k = 1 + 2 * int(12 * math.sin(math.pi * t))
        return cv2.blur(mix(), (k, k))
    if name == "zoom":
        return cv2.addWeighted(a, 1 - t, motion_frame(b, "out", t, (.5, .5)), t, 0)
    if name == "glitch":
        out = (a if t < .5 else b).copy()
        out[..., 2] = np.roll(out[..., 2], int(18 * math.sin(math.pi * t)), axis=1)
        for y in range(int(t * 97) % 40, h, 70):
            out[y:y + 14] = np.roll(out[y:y + 14], int(30 * math.sin(math.pi * t)), axis=1)
        return out
    return mix()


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

    fps = int(settings["fps"])
    w, h = output_size(settings["shape"], settings["quality"], stats)
    moods = plan_moods(stats, settings["mood"])
    secs = [MOODS[m][9] for m in moods]
    wanted = sum(secs) if settings["length"] == "auto" else float(settings["length"])
    start = int(settings["start"])
    if audio:
        song = audio_seconds(audio)
        if start >= song:
            start = 0                                # song is shorter than the start point
        if settings["music"] == "full" and song:
            wanted = song - start                    # overrides the length option
    wanted = min(wanted, MAX_VIDEO_DURATION)
    counts = [max(int(fps * 0.6), round(s * wanted / sum(secs) * fps)) for s in secs]
    total = sum(counts)
    duration = total / fps
    if duration > MAX_VIDEO_DURATION + 1:
        raise ValueError("Too many images for the time limit. Send fewer.")

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0"]
    if audio:
        cmd += ["-stream_loop", "-1", "-ss", str(start), "-i", audio, "-map", "0:v:0", "-map", "1:a:0",
                "-c:a", "aac", "-b:a", "128k", "-t", f"{duration:.3f}",
                "-af", f"volume={int(settings['volume']) / 100},alimiter=limit=0.95:level=0,"
                       f"afade=t=in:d=1,afade=t=out:st={max(0, duration - 2):.2f}:d=2"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-threads", "1", "-movflags", "+faststart", out]

    noise = np.random.default_rng(1)
    grain = [noise.normal(128, 1, (h, w)).astype(np.float32) - 128 for _ in range(4)]
    done, last, last_pct = 0, None, -5
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors)
        try:
            for i, path in enumerate(valid):
                mood = moods[i]
                trans, moves = MOODS[mood][7], MOODS[mood][8]
                strength = MOODS[mood][5]
                base = grade(fit_canvas(load_image(path), w, h), mood)
                move = "in" if stats[i]["close"] else moves[i % len(moves)]
                name = trans[i % len(trans)]
                overlap = min(counts[i] // 3, int(fps * (0.25 if mood == "energetic" else 0.55)))
                frame = None
                for f in range(counts[i]):
                    if stop.is_set():
                        raise Cancelled()
                    frame = motion_frame(base, move, f / max(1, counts[i] - 1), stats[i]["focus"])
                    if strength:
                        g = (grain[f % 4] * strength).astype(np.int16)
                        frame = cv2.add(frame, cv2.merge([g, g, g]), dtype=cv2.CV_8U)
                    shown = frame
                    if last is not None and f < overlap:
                        shown = transition(last, frame, name, (f + 1) / (overlap + 1))
                    if done < fps // 2:                      # fade in
                        shown = cv2.convertScaleAbs(shown, alpha=done / (fps // 2))
                    if total - done <= fps // 2:             # fade out
                        shown = cv2.convertScaleAbs(shown, alpha=(total - done - 1) / (fps // 2))
                    proc.stdin.write(np.ascontiguousarray(shown).tobytes())
                    done += 1
                    pct = done * 100 // total
                    if pct >= last_pct + 5:
                        last_pct = pct
                        progress(pct, i + 1, len(valid))
                last = frame
                del base
                gc.collect()
            proc.stdin.close()
            if proc.wait() != 0:
                errors.seek(0)
                raise RuntimeError("Encoding failed: " + errors.read().decode(errors="ignore")[-300:])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    used = sorted(set(moods))
    return duration, used, (w, h)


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
        per_row = 3 if key in ("mood", "fps", "length") else 4
        for n in range(0, len(choices), per_row):
            rows.append([btn(key, v, l) for v, l in choices[n:n + per_row]])
    rows.append([Btn("▶️ Create video", callback_data="iv:go:1"),
                 Btn("✖ Cancel", callback_data="iv:cancel:1")])
    return InlineKeyboardMarkup(rows)


def menu_text(s):
    music = "added ✅" if s["audio"] else "none (send an audio file to add it)"
    return (f"🎞️ **{image_count(s)} images ready**\n🎵 Music: {music}\n\n"
            "Choose options, or just tap **Create video**.\n"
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
    status = None
    try:
        status = await bot.send_message(s["chat"], "⏳ Waiting to render...", reply_markup=cancel)
        async with _render_slot:
            if s["stop"].is_set():
                raise Cancelled()
            await status.edit_text("🔍 Matching moods to your images...", reply_markup=cancel)
            paths = await asyncio.to_thread(collect_paths, s)
            state = {"p": (0, 0, len(paths))}
            task = asyncio.create_task(asyncio.to_thread(
                render_video, paths, s["settings"], s["audio"], out,
                lambda *p: state.update(p=p), s["stop"]))
            shown = 0
            while not task.done():
                await asyncio.wait([task], timeout=5)
                pct, cur, tot = state["p"]
                if pct > shown and not task.done():
                    shown = pct
                    try:
                        await status.edit_text(
                            f"🎬 Rendering {pct}%\n📸 {cur}/{tot}", reply_markup=cancel)
                    except Exception:
                        pass
            duration, moods, (w, h) = await task
        sent = await bot.send_video(
            s["chat"], out, supports_streaming=True, width=w, height=h, duration=int(duration),
            caption=(f"🎬 **Your video is ready!**\n⏱️ {int(duration)}s · {w}×{h} · "
                     f"{s['settings']['fps']} fps\n🎨 {', '.join(moods)}"))
        moderation.record(s["chat"], sent.id)
        await status.delete()
    except Cancelled:
        await status.edit_text("🛑 Cancelled.")
    except Exception as error:
        log.exception("render failed user=%s", user_id)
        if status:
            await status.edit_text(f"❌ Render failed: {str(error)[:500]}")
    finally:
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
            # typed suggestion, e.g. "romantic 9:16 30s 24fps 720p"
            changed = False
            for word in text.split():
                for key, choices in OPTIONS.items():
                    for value, _label in choices:
                        alias = {"fps": value + "fps", "quality": value + "p",
                                 "length": value + "s", "volume": value + "%"}.get(key, value)
                        if word == alias and value != "auto":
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
