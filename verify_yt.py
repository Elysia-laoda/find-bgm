# -*- coding: utf-8 -*-
"""Download candidate YouTube clips of the hidden music and score them against the user's clip.

Downloads are short excerpts used only for a local fingerprint comparison.
"""
import glob
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, HERE)

import av  # noqa: E402
import compare_bgm as cb  # noqa: E402
from yt_dlp import YoutubeDL  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))

BASE = HERE
CANDIDATES = [
    ("T82nL-DOHSg", "The Last Supper hidden music (Alireza Qorbani)"),
    ("j4NeHvfaW2E", "A musica escondida na ultima ceia (Mateus)"),
    ("018pS-2q35I", "Mousanz interpretation"),
    ("ndApVGxHr-I", "Da Vinci 'The Last Supper' music (Richard Kuklane)"),
]

RATIOS = [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25]


def download(vid):
    opts = {"format": "bestaudio/best", "outtmpl": f"{BASE}/yt_{vid}.%(ext)s",
            "quiet": True, "no_warnings": True, "noplaylist": True, "socket_timeout": 25}
    with YoutubeDL(opts) as ydl:
        ydl.download([f"https://youtu.be/{vid}"])
    files = [f for f in glob.glob(f"{BASE}/yt_{vid}.*") if not f.endswith(".part")]
    return files[0] if files else None


def decode(path):
    container = av.open(path)
    st = container.streams.audio[0]
    a = np.concatenate([f.to_ndarray() for f in container.decode(st)], axis=1)
    a = a.mean(axis=0).astype("float32")
    sr = int(st.sample_rate)
    if sr != cb.SR:
        n = int(len(a) * cb.SR / sr)
        idx = np.linspace(0, len(a) - 1, n)
        lo = np.floor(idx).astype(np.int64)
        hi = np.minimum(lo + 1, len(a) - 1)
        f = (idx - lo).astype("float32")
        a = (a[lo] * (1 - f) + a[hi] * f).astype("float32")
    return a


def main():
    clip = cb.load_any(cb.CLIP)
    Cc = cb.chroma(clip)
    for vid, label in CANDIDATES:
        try:
            path = download(vid)
            if not path:
                print(f"[{label}] download produced no file")
                continue
            x = decode(path)
            cy = cb.chroma(x)
            best = cb.match(Cc, cy, RATIOS)
            print(f"[{label}] {len(x)/cb.SR:.1f}s -> score={best[0]:.3f} ratio={best[1]} "
                  f"key={best[2]} offset={best[3]*0.1:.1f}s", flush=True)
            os.remove(path)
        except Exception as exc:  # noqa: BLE001
            print(f"[{label}] ERR {type(exc).__name__}: {str(exc)[:120]}", flush=True)


main()
