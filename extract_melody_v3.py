import os
# -*- coding: utf-8 -*-
"""Re-extract the melody in its true register (bells/celesta range) and probe a single note's
partials, so the v3 instrument patch can be built from measurements instead of guesses.
"""
import sys

import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, HERE)

import compare_bgm as cb  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FPS = 20
HOP = cb.SR // FPS
NFFT = 8192
LO, HI = 55, 92          # G3 .. G#6


def salience(x, harm=((0, 1.0), (12, 0.15), (19, 0.08))):
    n = 1 + (len(x) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * np.hanning(NFFT)[None, :], axis=1))
    freqs = np.fft.rfftfreq(NFFT, 1.0 / cb.SR)
    midi_bin = 69 + 12 * np.log2(np.maximum(freqs, 1e-6) / 440.0)
    sal = np.zeros((n, HI - LO + 1), dtype=np.float32)
    for m in range(LO, HI + 1):
        tot = np.zeros(n, dtype=np.float32)
        for h, w in harm:
            b = np.abs(midi_bin - (m + h)) < 0.35
            if b.any():
                tot += w * S[:, b].sum(axis=1)
        sal[:, m - LO] = tot
    rms = np.sqrt((x[idx] ** 2).mean(axis=1))
    sal[rms < 0.004] = 0.0
    return sal


def track(sal, floor=0.2, minf=3):
    dom = sal.argmax(axis=1)
    peak = sal.max(axis=1)
    ok = peak > floor * np.percentile(peak[peak > 0], 80)
    d = dom.copy()
    for i in range(1, len(dom) - 1):
        if dom[i - 1] == dom[i + 1] != dom[i]:
            d[i] = dom[i - 1]
    out, cur, st = [], None, 0
    for i, m in enumerate(d):
        v = m + LO if ok[i] else None
        if v != cur:
            if cur is not None and (i - st) >= minf:
                out.append((st / FPS, (i - st) / FPS, cur))
            cur, st = v, i
    if cur is not None and (len(d) - st) >= minf:
        out.append((st / FPS, (len(d) - st) / FPS, cur))
    return out


def main():
    x = cb.load_any(cb.CLIP)
    sal = salience(x)
    ev = track(sal)
    print(f"melody events (register {NAMES[LO%12]}{LO//12-1}..{NAMES[HI%12]}{HI//12-1}): {len(ev)}")
    for t, d, m in ev:
        print(f"  {t:5.2f}s {d:4.2f}s  {NAMES[m%12]}{m//12-1}")
    ms = [m for _, _, m in ev]
    print("register: min", min(ms), "median", int(np.median(ms)), "max", max(ms))
    print("pitch classes:", {NAMES[i]: int(c) for i, c in enumerate(np.bincount([m % 12 for m in ms], minlength=12)) if c})

    # a single isolated note: strongest peaks of its spectrum (which partial is the fundamental?)
    nfft = 16384
    mono = x
    for centre in (24.6, 25.3):
        seg = mono[int(centre * cb.SR): int(centre * cb.SR) + nfft] * np.hanning(nfft)
        S = np.abs(np.fft.rfft(seg))
        fr = np.fft.rfftfreq(nfft, 1 / cb.SR)
        band = (fr > 100) & (fr < 2500)
        idxs = np.argsort(S[band])[::-1][:300]
        picked = []
        for i in idxs:
            f = fr[band][i]
            if all(abs(f - p) > 25 for p in picked):
                picked.append(round(float(f), 1))
            if len(picked) >= 6:
                break
        print(f"note @{centre}s strongest partials:", sorted(picked))
        if picked:
            f0 = sorted(picked)[0]
            print("   ratios to lowest:", [round(f / f0, 2) for f in sorted(picked)])


if __name__ == "__main__":
    main()
