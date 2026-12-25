"""/aurl <url> and /auv (reply to a video): send back the full audio as MP3."""
import asyncio
import logging
import os
import subprocess
import tempfile

import imageio_ffmpeg
import yt_dlp
from pyrogram import filters
from pyrogram.handlers import MessageHandler

log = logging.getLogger("audio_extract")
MAX_SECONDS = 7200
MAX_BYTES = 2 * 1024 ** 3
_slot = asyncio.Semaphore(1)


def to_mp3(source, folder):
    out = os.path.join(folder, "audio.mp3")
    result = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", source,
         "-vn", "-c:a", "libmp3lame", "-b:a", "192k", out],
        capture_output=True, text=True, errors="ignore")
    if result.returncode != 0 or not os.path.exists(out):
        raise RuntimeError("No audio track found, or it could not be converted.")
    return out


def download(url, folder):
    def too_long(info, *, incomplete=False):
        if (info.get("duration") or 0) > MAX_SECONDS:
            return "Video is longer than 2 hours"

    options = {
        # audio only if the site offers it, otherwise a small video
        "format": "bestaudio/best[height<=?480]/best",
        "outtmpl": os.path.join(folder, "source.%(ext)s"),
        "noplaylist": True,
        "max_filesize": MAX_BYTES,
        "match_filter": too_long,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        ydl.extract_info(url, download=True)
    files = [f for f in os.listdir(folder) if f.startswith("source.") and not f.endswith(".part")]
    if not files:
        raise RuntimeError("Nothing downloaded (the video may be too long or too large).")
    return os.path.join(folder, files[0])


async def extract_and_send(message, get_source):
    status = await message.reply("⏳ Getting audio...")
    try:
        async with _slot:
            with tempfile.TemporaryDirectory() as folder:
                source = await get_source(folder)
                audio = await asyncio.to_thread(to_mp3, source, folder)
                await message.reply_audio(audio)
        await status.delete()
    except Exception as error:
        log.exception("audio extraction failed")
        await status.edit_text(f"❌ {str(error)[:500]}")


async def aurl(_, message):
    if len(message.command) < 2 or not message.command[1].startswith(("http://", "https://")):
        return await message.reply("Usage: `/aurl <video_url>`")
    url = message.command[1]
    await extract_and_send(message, lambda folder: asyncio.to_thread(download, url, folder))


async def auv(_, message):
    replied = message.reply_to_message
    if not replied or not (replied.video or replied.document):
        return await message.reply("Reply to a video with `/auv`.")

    async def get(folder):
        path = await replied.download(file_name=os.path.join(folder, "source.mp4"))
        if not path:
            raise RuntimeError("Video download failed.")
        return path

    await extract_and_send(message, get)


def register_audio_handlers(bot):
    bot.add_handler(MessageHandler(aurl, filters.command("aurl")))
    bot.add_handler(MessageHandler(auv, filters.command("auv")))
