import os
# -*- coding: utf-8 -*-
"""Sketch-transcribe the clip's melody: harmonic-sum salience -> note events + key estimate.

Not a definitive transcription: octaves and short notes can be off, but the pitch-class
sequence, register trend and note durations are reliable enough to extend the piece by score.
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


def salience(x):
    n = 1 + (len(x) - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(NFFT)[None, :]
    S = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(NFFT, 1.0 / cb.SR)
    midi_of_bin = 69 + 12 * np.log2(np.maximum(freqs, 1e-6) / 440.0)
    lo, hi = 36, 88                        # C2..E6
    sal = np.zeros((n, hi - lo + 1), dtype=np.float32)
    for m in range(lo, hi + 1):
        total = np.zeros(n, dtype=np.float32)
        for harm, weight in ((0, 1.0), (12, 0.6), (19, 0.4), (24, 0.25)):   # fundamental + harmonics
            target = m + harm
            m_bins = np.abs(midi_of_bin - target) < 0.35
            if m_bins.any():
                total += weight * S[:, m_bins].sum(axis=1)
        sal[:, m - lo] = total
    rms = np.sqrt((x[idx] ** 2).mean(axis=1))
    sal[rms < 0.005] = 0.0
    return sal


def notes_from_salience(sal, lo):
    dom = sal.argmax(axis=1)
    peak = sal.max(axis=1)
    frame_ok = peak > 0.15 * np.percentile(peak[peak > 0], 80)   # relative floor
    # 3-frame median filter on the pitch track to drop single-frame outliers
    dom_f = dom.copy()
    for i in range(1, len(dom) - 1):
        if not (dom[i - 1] == dom[i] == dom[i + 1]):
            if dom[i - 1] == dom[i + 1] != dom[i]:
                dom_f[i] = dom[i - 1]
    events = []
    cur, start = None, 0
    for i, m in enumerate(dom_f):
        val = m + lo if frame_ok[i] else None
        if val != cur:
            if cur is not None and (i - start) >= 3:            # >=150 ms
                events.append((start / FPS, (i - start) / FPS, cur))
            cur, start = val, i
    if cur is not None and (len(dom_f) - start) >= 3:
        events.append((start / FPS, (len(dom_f) - start) / FPS, cur))
    return events


def key_estimate(hist):
    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    h = hist / (hist.sum() + 1e-9)
    scores = []
    for r in range(12):
        scores.append(("major", r, float(np.corrcoef(np.roll(major, r), h)[0, 1])))
        scores.append(("minor", r, float(np.corrcoef(np.roll(minor, r), h)[0, 1])))
    scores.sort(key=lambda s: -s[2])
    return scores[:3]


def main():
    x = cb.load_any(cb.CLIP)
    sal = salience(x)
    lo = 36
    ev = notes_from_salience(sal, lo)
    print(f"clip {len(x)/cb.SR:.2f}s -> {len(ev)} note events")
    print("--- note events (start_s, dur_s, note) ---")
    for t, d, m in ev:
        print(f"  {t:6.2f}  {d:5.2f}  {NAMES[m % 12]}{m // 12 - 1}")
    hist = np.bincount([m % 12 for _, _, m in ev], minlength=12)
    print("pitch-class histogram:", dict(zip(NAMES, hist.tolist())))
    print("key candidates:", [(k, NAMES[r], round(s, 2)) for k, r, s in key_estimate(hist)])
    # how polyphonic is it?
    srt = np.sort(sal, axis=1)[:, ::-1]
    poly = float((srt[:, 1] > 0.5 * srt[:, 0]).mean())
    print(f"frames where a 2nd voice is within 6 dB of the top: {poly*100:.0f}%")
    # rough tempo: autocorrelation of the onset (salience-derivative) envelope
    env = np.maximum(0, np.diff(sal.sum(axis=1)))
    env -= env.mean()
    ac = np.correlate(env, env, mode="full")[len(env) - 1:]
    ac[:2] = 0
    lag = int(np.argmax(ac[:int(4 * FPS)]))
    if lag:
        print(f"strongest onset periodicity: {lag/FPS:.2f}s -> {60/(lag/FPS):.0f} BPM (beat level)")


main()
