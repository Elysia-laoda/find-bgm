import os
# -*- coding: utf-8 -*-
"""Second transcription pass with suppressed harmonics, plus a bass/melody split.

Compares the pitch track under strong- vs weak-harmonic summation so octave errors from the
organ's partials can be spotted.
"""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, HERE)

import compare_bgm as cb  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))

FPS = 20
HOP = cb.SR // FPS
NFFT = 8192
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
LO, HI = 36, 88


def salience(x, harm_weights):
    n = 1 + (len(x) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(NFFT)[None, :]
    S = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(NFFT, 1.0 / cb.SR)
    midi_of_bin = 69 + 12 * np.log2(np.maximum(freqs, 1e-6) / 440.0)
    sal = np.zeros((n, HI - LO + 1), dtype=np.float32)
    for m in range(LO, HI + 1):
        total = np.zeros(n, dtype=np.float32)
        for harm, weight in harm_weights:
            bins = np.abs(midi_of_bin - (m + harm)) < 0.35
            if bins.any():
                total += weight * S[:, bins].sum(axis=1)
        sal[:, m - LO] = total
    rms = np.sqrt((x[idx] ** 2).mean(axis=1))
    sal[rms < 0.005] = 0.0
    return sal


def track(sal, floor_ratio=0.15, min_frames=3):
    dom = sal.argmax(axis=1)
    peak = sal.max(axis=1)
    ok = peak > floor_ratio * np.percentile(peak[peak > 0], 80)
    dom_f = dom.copy()
    for i in range(1, len(dom) - 1):
        if dom[i - 1] == dom[i + 1] != dom[i]:
            dom_f[i] = dom[i - 1]
    out, cur, start = [], None, 0
    for i, m in enumerate(dom_f):
        val = m + LO if ok[i] else None
        if val != cur:
            if cur is not None and (i - start) >= min_frames:
                out.append((start / FPS, (i - start) / FPS, cur))
            cur, start = val, i
    if cur is not None and (len(dom_f) - start) >= min_frames:
        out.append((start / FPS, (len(dom_f) - start) / FPS, cur))
    return out


def show(tag, ev, lo_cut=53):
    print(f"--- {tag}: {len(ev)} events ---")
    lines = []
    for t, d, m in ev:
        nm = f"{NAMES[m % 12]}{m // 12 - 1}"
        lines.append(f"{t:5.2f}s {d:4.2f}s {nm}{'*' if m < lo_cut else ''}")
    for i in range(0, len(lines), 3):
        print("   " + " | ".join(lines[i:i + 3]))
    hist = np.bincount([m % 12 for _, _, m in ev], minlength=12)
    print("   histogram:", {NAMES[i]: int(c) for i, c in enumerate(hist) if c})


def main():
    x = cb.load_any(cb.CLIP)
    a = salience(x, ((0, 1.0), (12, 0.6), (19, 0.4), (24, 0.25)))
    b = salience(x, ((0, 1.0), (12, 0.15), (19, 0.08), (24, 0.05)))
    show("strong-harmonic model (may alias octaves up)", track(a))
    show("weak-harmonic model (melody + drone, '*' = below C4)", track(b))
    # split: bass track (below C4) and upper track
    bass_track = track(b * (np.arange(LO, HI + 1)[None, :] < 53), 0.15, 5)
    upper_track = track(np.where(np.arange(LO, HI + 1)[None, :] >= 53, b, 0), 0.25, 3)
    show("bass/drone layer", bass_track)
    show("upper layer", upper_track)


if __name__ == "__main__":
    main()
