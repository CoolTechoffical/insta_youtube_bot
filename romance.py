
"""Romantic labels, their overlays and saved couple style."""
import json
import math
import os

import library
import numpy as np
from PIL import Image, ImageDraw

SECONDS = 5

# key: (button, overlay, colour look, slow motion, caption)
TAGS = {
    "flying":    ("😘 Flying kiss", "fly", "romantic", False, "Sent with love"),
    "butterfly": ("🦋 Butterfly kiss", "butterfly", "rose", False, "Flutter of love"),
    "nose":      ("👃 Nose kiss", "hearts", "rose", False, "Little things, big love"),
    "forehead":  ("🤍 Forehead kiss", "bokeh", "romantic", True, "You're safe with me"),
    "cheek":     ("😚 Cheek kiss", "hearts", "rose", False, "Sweetest surprise"),
    "hand":      ("🤝 Hand kiss", "sparkle", "romantic", False, "Always yours"),
    "liplock":   ("💋 Lip lock", "petals", "romantic", True, "Forever starts here"),
    "hug":       ("🫂 Tight hug", "hearts", "romantic", True, "Home is here"),
    "backhug":   ("🤗 Back hug", "bokeh", "rose", True, "I've got you"),
    "hands":     ("👫 Holding hands", "sparkle", "romantic", False, "Never letting go"),
    "shoulder":  ("😌 On shoulder", "bokeh", "rose", True, "My quiet place"),
    "proposal":  ("💍 Proposal", "sparkle", "romantic", True, "Say yes to forever"),
    "ring":      ("💎 Ring exchange", "sparkle", "rose", True, "With this ring"),
    "dance":     ("💃 First dance", "petals", "rose", False, "Our first dance"),
    "garland":   ("🌸 Garlands", "petals", "romantic", True, "Two souls, one garland"),
    "cake":      ("🎂 Cake cutting", "hearts", "romantic", False, "Sweet beginnings"),
    "eyes":      ("👀 Eye contact", "bokeh", "romantic", True, "Lost in your eyes"),
    "smile":     ("☺️ Shy smile", "sparkle", "rose", False, "That smile"),
    "laugh":     ("😄 Laughing", "hearts", "rose", False, "Us, always"),
    "tears":     ("🥲 Happy tears", "bokeh", "romantic", True, "Happy tears"),

    "neck_kiss":      ("💋 Neck kiss", "petals", "rose", True, "A tender moment"),
    "lap_sitting":    ("🥰 Sitting on lap", "hearts", "romantic", True, "Right where I belong"),
    "massage":        ("🌹 Romantic massage", "bokeh", "romantic", True, "Relax and unwind"),
    "hair_touch":     ("🤍 Hair stroking", "sparkle", "rose", True, "The sweetest touch"),
    "embrace":        ("❤️ Close embrace", "hearts", "romantic", True, "Never let me go"),
    "forehead_touch": ("😊 Forehead touch", "sparkle", "romantic", True, "A moment of closeness"),
    "face_caress":    ("💗 Face caressing", "hearts", "rose", True, "Gentle affection"),

    # Additional non-graphic romance and intimacy labels
    "licking":         ("😘 Playful kiss", "hearts", "rose", True, "A playful moment"),
    "butt_touch":      ("❤️ Affectionate touch", "bokeh", "romantic", True, "A moment of closeness"),
    "breast_contact":  ("💕 Close embrace", "hearts", "romantic", True, "Close to my heart"),
    "intimate_touch":  ("💗 Intimate touch", "sparkle", "rose", True, "A gentle moment"),
    "body_caress":     ("🌹 Gentle caress", "petals", "romantic", True, "Tender affection"),
    "intimate_kiss":   ("💋 Passionate kiss", "hearts", "rose", True, "Lost in the moment"),
    "romantic_roleplay": ("🥰 Romantic roleplay", "bokeh", "romantic", True, "Our special moment"),
    "intimate_scene":  ("❤️ Intimate moment", "petals", "romantic", True, "Just you and me"),
    "scene_aftermath": ("🤍 Afterglow moment", "bokeh", "rose", True, "A moment to remember"),

    # Used only by Auto Romance
    "auto_two":   ("Couple moment", "hearts", "romantic", True, "You and me"),
    "auto_smile": ("Smile moment", "sparkle", "rose", False, "That smile"),
    "auto_soft":  ("Soft moment", "bokeh", "romantic", True, "A moment to keep"),
}


def _heart(d, x, y, r, colour):
    d.ellipse((x - r, y - r, x, y), fill=colour)
    d.ellipse((x, y - r, x + r, y), fill=colour)
    d.polygon(
        [
            (x - r, y - r // 2),
            (x + r, y - r // 2),
            (x, y + r)
        ],
        fill=colour
    )


def overlay(path, kind, W, H, t0, t1):
    """Draws the decoration and returns how ffmpeg should move it."""

    r = max(6, int(min(W, H) * 0.028))
    when = f":enable='between(t,{t0:.2f},{t1:.2f})'"

    if kind == "fly":
        # One big heart crossing the screen
        img = Image.new("RGBA", (r * 8, r * 8))
        _heart(
            ImageDraw.Draw(img),
            r * 4,
            r * 4,
            r * 3,
            (255, 50, 110, 225)
        )
        img.save(path)

        p = f"(t-{t0:.2f})/2"

        return (
            f"x='-w+(W+w)*mod({p}\\,1)':"
            f"y='H*0.5-H*0.3*sin(PI*mod({p}\\,1))'"
            + when
        )

    img = Image.new("RGBA", (W, H * 2))
    d = ImageDraw.Draw(img)

    rng = np.random.default_rng(len(kind))

    for n, (px, py, size) in enumerate(rng.random((18, 3))):
        s = int(r * (0.6 + size))

        # Keep faces clear
        x = (
            int(px * W * 0.28)
            if n % 2
            else int(W - px * W * 0.28)
        )

        for base in (0, H):
            y = int(py * H) + base

            if kind == "hearts":
                _heart(
                    d,
                    x,
                    y,
                    s,
                    (255, 70, 130, 180)
                )

            elif kind == "petals":
                d.ellipse(
                    (
                        x - s,
                        y - s // 2,
                        x + s,
                        y + s // 2
                    ),
                    fill=(230, 40, 90, 190)
                )

            elif kind == "bokeh":
                d.ellipse(
                    (
                        x - s * 2,
                        y - s * 2,
                        x + s * 2,
                        y + s * 2
                    ),
                    fill=(255, 215, 180, 70)
                )

            elif kind == "sparkle":
                d.line(
                    (x - s, y, x + s, y),
                    fill=(255, 225, 140, 235),
                    width=2
                )
                d.line(
                    (x, y - s, x, y + s),
                    fill=(255, 225, 140, 235),
                    width=2
                )

            else:
                # Butterfly: four wings and a body
                for side in (-1, 1):
                    d.ellipse(
                        (
                            x + min(0, side * s),
                            y - s,
                            x + max(0, side * s),
                            y
                        ),
                        fill=(190, 120, 255, 210)
                    )

                    d.ellipse(
                        (
                            x + min(0, side * s),
                            y,
                            x + max(0, side * s),
                            y + s * 2 // 3
                        ),
                        fill=(255, 140, 200, 210)
                    )

                d.line(
                    (x, y - s, x, y + s * 2 // 3),
                    fill=(60, 20, 60, 255),
                    width=2
                )

    img.save(path)

    speed = H // 9

    if kind in ("petals",):
        # Fall down
        return (
            f"x=0:y='-H+mod(t*{speed}\\,{H})'"
            + when
        )

    sway = f"{r}*sin(t*3)" if kind == "butterfly" else "0"

    return (
        f"x='{sway}':y='-mod(t*{speed}\\,{H})'"
        + when
    )


# ---------------- SAVED COUPLE STYLE ----------------

def _file():
    return os.path.join(library.ROOT, "styles.json")


def load_style(user_id):
    try:
        with open(_file()) as f:
            return json.load(f).get(str(user_id), {})

    except (OSError, ValueError):
        return {}


def save_style(user_id, s):
    os.makedirs(library.ROOT, exist_ok=True)

    try:
        with open(_file()) as f:
            data = json.load(f)

    except (OSError, ValueError):
        data = {}

    data[str(user_id)] = {
        "settings": s["settings"],
        "intro_text": s["intro_text"],
        "outro_text": s["outro_text"]
    }

    with open(_file(), "w") as f:
        json.dump(data, f)
