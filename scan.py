"""Checks every second of the video for close two-person moments (rules, not a trained AI)."""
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
        add(front.detectMultiScale(gray, 1.15, 5, minSize=(32, 32)))
    if side is not None:
        add(side.detectMultiScale(gray, 1.15, 5, minSize=(32, 32)))
        width = gray.shape[1]
        add([(width - x - w, y, w, h) for x, y, w, h in
             side.detectMultiScale(cv2.flip(gray, 1), 1.15, 5, minSize=(32, 32))])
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


def scan(path, info, stop, front=None, side=None, limit=10):
    """Returns [(second, strength)] for the strongest moments, in time order."""
    front = front or load_cascade("haarcascade_frontalface_default.xml")
    side = side or load_cascade("haarcascade_profileface.xml")
    w = 640
    h = max(2, int(w * info["h"] / info["w"]) // 2 * 2)
    proc = subprocess.Popen([FFMPEG, "-loglevel", "error", "-i", path, "-an", "-vf",
                             f"fps=1,scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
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
    finally:
        proc.kill()
        proc.wait()
    chosen = []
    for t in np.argsort(-np.array(scores), kind="stable"):
        if not scores or scores[t] <= 0 or len(chosen) >= limit:
            break
        if all(abs(int(t) - c) >= 8 for c, _ in chosen):
            chosen.append((int(t), float(scores[t])))
    return sorted(chosen)
