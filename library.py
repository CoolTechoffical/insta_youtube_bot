"""Video history, local cache and link downloads for /edit and /editurl."""
import asyncio
import hashlib
import ipaddress
import json
import logging
import os
import shutil
import socket
import time
from urllib.parse import urlparse

import imageio_ffmpeg

log = logging.getLogger("library")
ROOT = os.environ.get("HISTORY_DIR", "video_history")      # persistent disk path, if you have one
CACHE = os.path.join(ROOT, "cache")
INDEX = os.path.join(ROOT, "history.json")
CHANNEL = int(os.environ.get("HISTORY_CHANNEL", "0") or 0)  # private channel, bot is admin
CACHE_LIMIT = int(os.environ.get("CACHE_MB", "1500")) * 1024 * 1024
data, _loaded, _lock = {}, False, asyncio.Lock()


def key_for(text):
    return hashlib.sha1(text.encode()).hexdigest()[:12]


async def load(client):
    """Local file first; after a restart, the copy pinned in the channel."""
    global _loaded
    async with _lock:
        if _loaded:
            return
        os.makedirs(CACHE, exist_ok=True)
        try:
            if not os.path.exists(INDEX) and CHANNEL:
                pinned = (await client.get_chat(CHANNEL)).pinned_message
                if pinned and pinned.document:
                    await pinned.download(file_name=os.path.abspath(INDEX))
            if os.path.exists(INDEX):
                with open(INDEX) as f:
                    data.update(json.load(f))
        except Exception:
            log.exception("could not load history")
        _loaded = True


async def save(client):
    async with _lock:
        with open(INDEX, "w") as f:
            json.dump(data, f)
        if not CHANNEL:
            return
        try:
            old = (await client.get_chat(CHANNEL)).pinned_message
            new = await client.send_document(CHANNEL, os.path.abspath(INDEX))
            await new.pin(disable_notification=True)
            if old and old.document:
                await old.delete()
        except Exception:
            log.exception("could not back up history")


def mine(user_id):
    rows = [(k, v) for k, v in data.get(str(user_id), {}).items()]
    return sorted(rows, key=lambda r: -r[1]["time"])


def get(user_id, key):
    return data.get(str(user_id), {}).get(key)


async def remember(client, user_id, key, src, title, ref=None):
    """ref = (chat, message) where Telegram already holds the video."""
    cached = os.path.join(CACHE, key)
    if not os.path.exists(cached):
        _trim(os.path.getsize(src))
        try:
            _link(src, cached)
        except OSError:
            log.warning("could not cache %s", key)
    old = get(user_id, key) or {}
    ref = ref or old.get("ref")
    if CHANNEL and not old.get("ref_saved"):
        try:
            copy = await client.send_document(CHANNEL, cached, file_name=f"{key}.mp4",
                                              force_document=True)
            ref, old["ref_saved"] = (CHANNEL, copy.id), True
        except Exception:
            log.exception("could not store the video in the channel")
    data.setdefault(str(user_id), {})[key] = {
        "title": title[:60], "time": time.time(), "ref": ref, "ref_saved": old.get("ref_saved", False)}
    await save(client)


def _link(src, dest):
    try:
        os.link(src, dest)              # no extra disk space
    except OSError:
        shutil.copyfile(src, dest)      # history is on a different disk


def _trim(incoming):
    files = sorted((os.path.join(CACHE, n) for n in os.listdir(CACHE)), key=os.path.getmtime)
    total = sum(map(os.path.getsize, files))
    while files and total + incoming > CACHE_LIMIT:
        oldest = files.pop(0)
        total -= os.path.getsize(oldest)
        os.remove(oldest)


async def restore(client, user_id, key, dest, progress=None):
    """Cache -> Telegram -> the original link. Returns True if nothing was downloaded."""
    cached = os.path.join(CACHE, key)
    if os.path.exists(cached):
        os.utime(cached)
        _link(cached, dest)
        return True
    item = get(user_id, key)
    if item and item.get("ref"):
        message = await client.get_messages(*item["ref"])
        if message and (message.video or message.document):
            await message.download(file_name=dest, progress=progress)
            return False
    if item and item["title"].startswith("http"):
        await asyncio.to_thread(fetch_url, item["title"], dest, {"stop": False})
        return False
    raise ValueError("That video is no longer stored. Please send it again.")


def check_url(url):
    host = urlparse(url).hostname
    if urlparse(url).scheme not in ("http", "https") or not host:
        raise ValueError("Send a full link starting with https://")
    for info in socket.getaddrinfo(host, None):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise ValueError("That link is not allowed.")


def fetch_url(url, dest, state):
    import yt_dlp
    check_url(url)
    folder = dest + ".dl"
    os.makedirs(folder, exist_ok=True)

    def hook(info):
        if state["stop"]:
            raise yt_dlp.utils.DownloadCancelled()
        if info.get("downloaded_bytes", 0) > 2000 * 1024 * 1024:
            raise yt_dlp.utils.DownloadCancelled("over 2 GB")

    def too_long(info, *, incomplete=False):
        if (info.get("duration") or 0) > 3600:
            return "Maximum length is 1 hour."

    options = {"outtmpl": os.path.join(folder, "video.%(ext)s"), "noplaylist": True, "quiet": True,
               "format": "bv*[height<=720]+ba/b[height<=720]/b", "merge_output_format": "mp4",
               "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(), "progress_hooks": [hook],
               "match_filter": too_long, "max_filesize": 2000 * 1024 * 1024}
    if os.environ.get("COOKIES_FILE"):
        options["cookiefile"] = os.environ["COOKIES_FILE"]
    try:
        with yt_dlp.YoutubeDL(options) as tool:
            tool.download([url])
        files = [os.path.join(folder, n) for n in os.listdir(folder) if not n.endswith(".part")]
        if not files:
            raise ValueError("No video could be downloaded (too long, too big or private).")
        os.replace(max(files, key=os.path.getsize), dest)
        return True
    finally:
        shutil.rmtree(folder, ignore_errors=True)
