"""Ban users and remove the videos the bot sent them. Admin IDs come from ADMIN_ID."""
import json
import logging
import os

from pyrogram import filters
from pyrogram.handlers import CallbackQueryHandler, MessageHandler

log = logging.getLogger("moderation")
FILE = "moderation.json"


def _ids(name):
    return {int(x) for x in os.environ.get(name, "").replace(",", " ").split() if x.isdigit()}


ADMINS = _ids("ADMIN_ID")
try:
    with open(FILE) as f:
        data = json.load(f)
except (OSError, ValueError):
    data = {"banned": [], "videos": {}}


def save():
    with open(FILE, "w") as f:
        json.dump(data, f)


def is_banned(user_id):
    return user_id not in ADMINS and (user_id in _ids("BANNED_IDS") or user_id in data["banned"])


def record(chat_id, message_id):
    data["videos"].setdefault(str(chat_id), []).append(message_id)
    save()


async def block(_, update):
    if update.from_user and is_banned(update.from_user.id):
        if hasattr(update, "data"):
            await update.answer("You are banned.", show_alert=True)
        else:
            await update.reply("🚫 You are banned from this bot.")
        update.stop_propagation()


def target(message):
    if len(message.command) > 1 and message.command[1].isdigit():
        return int(message.command[1])
    return None


async def ban(client, message):
    user_id = target(message)
    if not user_id or user_id in ADMINS:
        return await message.reply("Usage: /ban USER_ID")
    if user_id not in data["banned"]:
        data["banned"].append(user_id)
    removed = 0
    for message_id in data["videos"].pop(str(user_id), []):
        try:
            removed += bool(await client.delete_messages(user_id, message_id))
        except Exception:
            log.exception("could not delete video")
    save()
    await message.reply(f"🚫 Banned {user_id}. Videos removed: {removed}")


async def unban(_, message):
    user_id = target(message)
    if user_id in data["banned"]:
        data["banned"].remove(user_id)
        save()
    await message.reply("✅ Done.")


async def report(client, message):
    if not message.reply_to_message:
        return await message.reply("Reply to the video with /report")
    for admin in ADMINS:
        await message.reply_to_message.forward(admin)
        await client.send_message(admin, f"⚠️ Report from {message.from_user.id}")
    await message.reply("Report sent." if ADMINS else "No admin is set up yet.")


def register_moderation(bot):
    bot.add_handler(MessageHandler(block, filters.all), group=-2)
    bot.add_handler(CallbackQueryHandler(block), group=-2)
    admin = filters.user(list(ADMINS))
    bot.add_handler(MessageHandler(ban, filters.command("ban") & admin))
    bot.add_handler(MessageHandler(unban, filters.command("unban") & admin))
    bot.add_handler(MessageHandler(report, filters.command("report")))
