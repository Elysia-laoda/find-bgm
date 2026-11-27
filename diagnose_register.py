import os
# -*- coding: utf-8 -*-
"""Diagnose the register/pitch error of v3 by comparing spectra at the same instants, then
re-extract the melody with a fundamental-aware rule (lowest strong peak with harmonic support).

Why: the measured timbre has the 2nd partial LOUDER than the fundamental, so a peak-picking
transcriber can lock onto 2f and play everything an octave high.
"""
import sys

import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, HERE)

import compare_bgm as cb  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))

FS = 22050
NFFT = 16384
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def top_peaks(x, centre, win=0.60, n=6, lo=120, hi=3000):
    seg = x[int(centre * FS): int((centre + win) * FS)]
    if len(seg) < NFFT:
        seg = np.pad(seg, (0, NFFT - len(seg)))
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), NFFT))
    f = np.fft.rfftfreq(NFFT, 1 / FS)
    m = (f > lo) & (f < hi)
    idx = np.argsort(S[m])[::-1]
    picked = []
    for i in idx:
        fr = f[m][i]
        if all(abs(fr - p[0]) > 30 for p in picked):
            picked.append((float(fr), float(S[m][i])))
        if len(picked) >= n:
            break
    return sorted(picked)


def amp_at(x, centre, freq, win=0.60):
    seg = x[int(centre * FS): int((centre + win) * FS)]
    if len(seg) < NFFT:
        seg = np.pad(seg, (0, NFFT - len(seg)))
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), NFFT))
    f = np.fft.rfftfreq(NFFT, 1 / FS)
    k = np.argmin(np.abs(f - freq))
    return float(S[max(0, k - 2):k + 3].max())


def main():
    clip = cb.load_any(cb.CLIP)
    gen = cb.load_any(HERE + '/v3_first_half_generated.wav')

    print("=== spectrum at the same instants: original vs v3 generated ===")
    for t in (0.5, 5.2, 12.6, 20.6, 24.3, 27.1):
        po = top_peaks(clip, t)
        pg = top_peaks(gen, t)
        print(f"\nt={t:5.2f}s")
        print("   original:", ", ".join(f"{f:6.1f}Hz" for f, _ in po))
        print("   v3      :", ", ".join(f"{f:6.1f}Hz" for f, _ in pg))

    print("\n=== per-note octave test: is the octave BELOW each transcribed note present? ===")
    from extract_melody_v3 import salience, track
    ev = track(salience(clip))
    down = 0
    for t, d, m in ev[:20]:
        f = 440.0 * 2 ** ((m - 69) / 12)
        a_hi = amp_at(clip, t, f)
        a_lo = amp_at(clip, t, f / 2)
        ratio = 20 * np.log10(a_lo / (a_hi + 1e-12) + 1e-12)
        flag = "  <-- octave below is strong" if ratio > -12 else ""
        if ratio > -12:
            down += 1
        print(f"  {t:5.2f}s {NAMES[m%12]}{m//12-1:>2}: E(f)={a_hi:8.1f} E(f/2)={a_lo:8.1f} "
              f"({ratio:6.1f} dB){flag}")
    print(f"\n  notes whose octave-below is within 12 dB: {down}/{len(ev[:20])}")


main()
