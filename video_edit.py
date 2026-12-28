"""/edit (reply to a video): scan scenes and highlights, cut, add effects, send back."""
import asyncio
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time

import imageio_ffmpeg
import moderation
import numpy as np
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
    "romantic": "colorbalance=rs=.08:rm=.08:bm=.03,eq=saturation=1.2:brightness=.02",
    "cinematic": "eq=contrast=1.12:saturation=.92,colorbalance=bs=.08:rh=.05,vignette",
    "vivid": "eq=saturation=1.4:contrast=1.08",
    "vintage": "eq=saturation=.7:contrast=.93:brightness=.03,colorbalance=rm=.08:bm=-.08,vignette",
    "noir": "hue=s=0,eq=contrast=1.2,vignette",
}
OPTIONS = {
    "mode": [("full", "🎞 Full video"), ("high", "⭐ Highlights only")],
    "quality": [("orig", "Original (fast cut)"), ("360", "360p"), ("480", "480p"), ("720", "720p")],
    "look": [(k, k.title()) for k in LOOKS] + [("all", "🌈 All, scene by scene")],
    "zoom": [("off", "No zoom"), ("on", "🔍 Scene zoom")],
    "fade": [("off", "No fade"), ("on", "Fade between scenes")],
    "mark": [("off", "No marking"), ("on", "🟨 Frame highlights")],
}
DEFAULTS = {"mode": "full", "quality": "480", "look": "romantic", "zoom": "on",
            "fade": "on", "mark": "on"}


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
    return {"seconds": int(h) * 3600 + int(m) * 60 + float(s), "w": int(video[1]),
            "h": int(video[2]), "audio": "Audio:" in text}


def find_scenes(path):
    """Looks only at key frames, so an hour-long video does not take all day."""
    text = subprocess.run(
        [FFMPEG, "-skip_frame", "nokey", "-i", path, "-an",
         "-vf", "scale=160:-2,select='gt(scene,0.3)',showinfo", "-f", "null", "-"],
        capture_output=True, text=True, errors="ignore").stderr
    marks = [0.0]
    for found in re.finditer(r"pts_time:([\d.]+)", text):
        if float(found[1]) - marks[-1] >= 8:
            marks.append(float(found[1]))
    return marks


def find_highlights(path, info, marks):
    """Loudest 10-second parts (laughter, cheering, music); about 10% of the video."""
    total = info["seconds"]
    scores = []
    if info["audio"]:
        proc = subprocess.Popen([FFMPEG, "-loglevel", "error", "-i", path, "-vn", "-ac", "1",
                                 "-ar", "4000", "-f", "s16le", "-"], stdout=subprocess.PIPE)
        while chunk := proc.stdout.read(80000):          # 10 seconds
            a = np.frombuffer(chunk[:len(chunk) // 2 * 2], np.int16).astype(np.float32)
            scores.append(float(np.sqrt(np.mean(a * a))) if a.size else 0)
        proc.wait()
    if not scores:   # no sound: prefer parts with many scene changes
        scores = [sum(n <= m < n + 10 for m in marks) for n in range(0, int(total), 10)]
    want = max(1, int(min(600, max(30, total * 0.1)) // 10))
    best = sorted(range(len(scores)), key=lambda i: -scores[i])[:want]
    ranges = []
    for i in sorted(best):
        a, b = i * 10.0, min(total, i * 10.0 + 10)
        if b - a < 1:
            continue
        if ranges and a <= ranges[-1][1]:
            ranges[-1][1] = b
        else:
            ranges.append([a, b])
    return ranges or [[0.0, min(total, 10.0)]]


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


# ---------------- RENDER ----------------
def segments(ranges, marks):
    """Split the kept ranges at scene marks, never longer than 60 s."""
    out = []
    for a, b in ranges:
        points = [a] + [m for m in marks if a + 3 < m < b - 3] + [b]
        for x, y in zip(points, points[1:]):
            while y - x > 63:
                out.append((x, x + 60))
                x += 60
            out.append((x, y))
    return out


def filters_for(cfg, n, length, info, high):
    q = int(cfg["quality"])
    q = min(q, min(info["w"], info["h"]))
    q -= q % 2
    chain = [f"scale={-2 if info['w'] >= info['h'] else q}:{q if info['w'] >= info['h'] else -2}"]
    if cfg["zoom"] == "on" and n % 2:          # alternate wide and close scenes
        chain.append("scale=trunc(iw*0.56)*2:-2,crop=trunc(iw/2.24)*2:trunc(ih/2.24)*2")
    look = cfg["look"]
    if look == "all":
        names = [k for k in LOOKS if k != "none"]
        look = names[n % len(names)]
    if LOOKS[look]:
        chain.append(LOOKS[look])
    if cfg["mark"] == "on" and high:
        chain.append("drawbox=x=0:y=0:w=iw:h=ih:color=gold@0.9:t=8")
    if cfg["fade"] == "on" and length > 2:
        chain.append(f"fade=t=in:d=0.4,fade=t=out:st={length - 0.4:.2f}:d=0.4")
    chain += ["fps=24", "setsar=1", "format=yuv420p"]
    return ",".join(chain)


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


async def render(s, progress):
    cfg, info, src = s["settings"], s["info"], s["src"]
    ranges = s["cuts"] or (s["high"] if cfg["mode"] == "high" else [[0.0, info["seconds"]]])
    fast = cfg["quality"] == "orig"          # no re-encoding, so no effects
    parts = [tuple(r) for r in ranges] if fast else segments(ranges, s["marks"])
    seconds = sum(b - a for a, b in parts)
    # keep the result below Telegram's 2 GB limit
    kbps = min(2500, int(1800 * 8000 / max(seconds, 1)) - 128)
    files = []
    for n, (a, b) in enumerate(parts):
        piece = os.path.join(s["work"], f"part_{n:04d}.ts")
        args = ["-ss", f"{a:.3f}", "-i", src, "-t", f"{b - a:.3f}", "-map", "0:v:0", "-map", "0:a:0?"]
        if fast:
            args += ["-c", "copy"]
        else:
            high = any(a < y and b > x for x, y in s["high"])
            args += ["-vf", filters_for(cfg, n, b - a, info, high), "-c:v", "libx264",
                     "-preset", "ultrafast", "-crf", "25", "-maxrate", f"{kbps}k",
                     "-bufsize", f"{kbps * 2}k", "-threads", "1",
                     "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2"]
        await ffmpeg(args + [piece], s)
        files.append(piece)
        await progress((n + 1) * 100 // len(parts))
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
        buttons = [Btn(("✅ " if s["settings"][key] == v else "") + label,
                       callback_data=f"ve:{key}:{v}") for v, label in choices]
        rows += [buttons[i:i + 3] for i in range(0, len(buttons), 3)]
    rows.append([Btn("▶️ Create video", callback_data="ve:go:1"), CANCEL.inline_keyboard[0][0]])
    return InlineKeyboardMarkup(rows)


def report(s):
    info = s["info"]
    marks = ", ".join(clock(m) for m in s["marks"][:30])
    high = "\n".join(f"⭐ {clock(a)} – {clock(b)}" for a, b in s["high"][:15])
    return (f"🎬 **Video checked**\n⏱ {clock(info['seconds'])} · {info['w']}×{info['h']}\n\n"
            f"**Scenes ({len(s['marks'])}):** {marks}\n\n**Highlights:**\n{high}\n\n"
            "To keep only some parts, send: `cut 0:10-1:30, 5:00-6:00`\n"
            "Original = quick cut without effects. Long videos with effects can take many hours.")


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

    async def on_edit(client, message):
        user_id = message.from_user.id
        target = message.reply_to_message
        media = target and (target.video or target.document)
        if not media or not (target.video or str(media.mime_type).startswith("video/")):
            return await message.reply("Reply to a video with /edit")
        if user_id in sessions:
            return await message.reply("Finish or cancel your current edit first.")
        size = media.file_size or 0
        if size > MAX_SIZE:
            return await message.reply("Maximum size is 2 GB.")
        free = shutil.disk_usage(WORK_DIR).free
        if free < size * 2.2:
            return await message.reply(f"Not enough server disk space ({free // 1048576} MB free).")
        work = tempfile.mkdtemp(prefix=f"{user_id}_", dir=WORK_DIR)
        s = sessions[user_id] = {"work": work, "src": os.path.abspath(os.path.join(work, "input")),
                                 "settings": dict(DEFAULTS), "state": "busy", "stop": False,
                                 "cuts": None, "chat": message.chat.id}
        status = await message.reply("⬇️ Downloading...", reply_markup=CANCEL)
        awake = asyncio.create_task(keep_awake())
        last = [time.monotonic()]

        async def downloading(done, total):
            if s["stop"]:
                client.stop_transmission()
            if total and time.monotonic() - last[0] > 10:
                last[0] = time.monotonic()
                await status.edit_text(f"⬇️ Downloading {done * 100 // total}%", reply_markup=CANCEL)

        try:
            path = await target.download(file_name=s["src"], progress=downloading)
            if s["stop"]:
                raise Cancelled()
            if not path:
                raise RuntimeError("Download failed, please try again.")
            s["info"] = await asyncio.to_thread(probe, s["src"])
            if s["info"]["seconds"] > MAX_SECONDS + 5:
                raise ValueError("Maximum length is 1 hour.")
            async with _render_slot:
                await status.edit_text("🔍 Finding scenes and highlights...", reply_markup=CANCEL)
                s["marks"] = await asyncio.to_thread(find_scenes, s["src"])
                s["high"] = await asyncio.to_thread(find_highlights, s["src"], s["info"], s["marks"])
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
            await status.edit_text(f"❌ {str(error)[:400]}")
        finally:
            awake.cancel()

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

    async def on_cut(_, message):
        s = message.from_user and sessions.get(message.from_user.id)
        if not s or s["state"] != "menu":
            return
        cuts = parse_cuts(message.text, s["info"]["seconds"])
        if not cuts:
            return await message.reply("Write it like: cut 0:10-1:30, 5:00-6:00")
        s["cuts"] = cuts
        kept = ", ".join(f"{clock(a)}–{clock(b)}" for a, b in cuts)
        await message.reply(f"✂️ Keeping: {kept}", reply_markup=keyboard(s))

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
        if key == "go":
            s["state"] = "busy"
            asyncio.create_task(make(client, user_id, query.message))
        elif s["settings"][key] != value:
            s["settings"][key] = value
            if key == "mode":
                s["cuts"] = None
            await query.message.edit_reply_markup(keyboard(s))

    bot.add_handler(MessageHandler(on_edit, filters.command("edit")), group=2)
    bot.add_handler(MessageHandler(on_cut, filters.regex(r"(?i)^\s*cut\b")), group=3)
    bot.add_handler(CallbackQueryHandler(on_button, filters.regex(r"^ve:")), group=2)
    log.info("video_edit handlers registered")
