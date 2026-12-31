"""Checks every second of the video for close two-person moments (rules, not a trained AI)."""
import math
import os
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def load_cascade(name):
    """Uses the XML file beside this script if you added it, else the one inside OpenCV."""
    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    path = local if os.path.exists(local) else cv2.data.haarcascades + name
    found = cv2.CascadeClassifier(path)
    return None if found.empty() else found


def find_faces(gray, front, side):
    """Front faces plus side faces looking left or right."""
    boxes = []

    def add(found):
        for x, y, w, h in found:
            cx, cy = x + w / 2, y + h / 2
            if all(abs(cx - a - c / 2) > c / 2 or abs(cy - b - d / 2) > d / 2 for a, b, c, d in boxes):
                boxes.append((int(x), int(y), int(w), int(h)))

    if front is not None:
        add(front.detectMultiScale(gray, 1.2, 4, minSize=(24, 24)))
    if side is not None and len(boxes) < 2:        # skip when already found
        add(side.detectMultiScale(gray, 1.2, 4, minSize=(24, 24)))
        width = gray.shape[1]
        add([(width - x - w, y, w, h) for x, y, w, h in
             side.detectMultiScale(cv2.flip(gray, 1), 1.2, 4, minSize=(24, 24))])
    return boxes


def closeness(boxes):
    """0 = not close. Higher = two similar-sized faces nearer to each other."""
    best = 0.0
    for i, (x, y, w, h) in enumerate(boxes):
        for a, b, c, d in boxes[i + 1:]:
            if min(w, c) / max(w, c) < 0.55:
                continue
            gap = np.hypot(x + w / 2 - a - c / 2, y + h / 2 - b - d / 2) / ((w + c) / 2)
            if gap < 1.8:
                best = max(best, 1.8 - float(gap))
    return best


def scan(path, info, stop, front=None, side=None, limit=10, progress=None):
    """Returns [(second, strength)] for the strongest moments, in time order."""
    front = front or load_cascade("haarcascade_frontalface_default.xml")
    side = side or load_cascade("haarcascade_profileface.xml")
    short = 320                                       # smaller frames = much faster
    k = short / min(info["w"], info["h"])
    w, h = max(2, int(info["w"] * k) // 2 * 2), max(2, int(info["h"] * k) // 2 * 2)
    step = max(1, math.ceil(info["seconds"] / 1200))  # long videos: every few seconds
    total = max(1, math.ceil(info["seconds"] / step))
    proc = subprocess.Popen([FFMPEG, "-loglevel", "error", "-i", path, "-an", "-vf",
                             f"fps=1/{step},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                            stdout=subprocess.PIPE)
    scores = []
    try:
        while len(raw := proc.stdout.read(w * h)) == w * h:
            if stop():
                return []
            boxes = find_faces(np.frombuffer(raw, np.uint8).reshape(h, w), front, side)
            score = closeness(boxes)
            # faces that were close and then overlap often show up as one face
            if not score and boxes and scores[-2:] and max(scores[-2:]) > 0.5:
                score = max(scores[-2:]) * 0.8
            scores.append(score)
            if progress:
                progress(min(len(scores), total), total)
    finally:
        proc.kill()
        proc.wait()
    if not scores and not stop():
        raise RuntimeError("Could not read any picture from this video.")
    chosen = []
    for t in np.argsort(-np.array(scores), kind="stable"):
        if not scores or scores[t] <= 0 or len(chosen) >= limit:
            break
        second = int(t) * step
        if all(abs(second - c) >= 8 for c, _ in chosen):
            chosen.append((second, float(scores[t])))
    return sorted(chosen)
