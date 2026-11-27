import os
# -*- coding: utf-8 -*-
"""Proper pipe-organ render: sustained tone (no decay), full partial stack, tremulant,
church reverb (decorrelated stereo), then join with the original clip.

The earlier render sounded 8-bit because every note decayed exponentially and there was no
space. Organs hold a steady tone while the key is down; the room does the rest.

Outputs: organ_v2_extension.wav, organ_v2_full.wav, organ_v2_sketch.wav (transcription check)
"""
import sys

import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, HERE)

import compare_bgm as cb  # noqa: E402
from extend_piece import BAR, BASS, UPPER, TOTAL  # noqa: E402
from transcribe_clip2 import salience, track  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))

FS = 44100
rng = np.random.default_rng(3)


def freq(m):
    return 440.0 * 2 ** ((m - 69) / 12)


# partials: (harmonic number, amplitude, detune cents)
PARTIALS = [(1, 1.00, 0.0), (2, 0.55, -1.5), (3, 0.42, 2.0), (4, 0.30, -2.5),
            (5, 0.16, 3.0), (6, 0.22, -3.5), (7, 0.10, 4.0), (8, 0.14, -4.5),
            (10, 0.07, 5.0), (12, 0.05, -5.5)]


def pipe(f, dur, trem=None):
    n = int((dur + 0.25) * FS)
    t = np.arange(n) / FS
    y = np.zeros(n)
    for h, amp, cents in PARTIALS:
        fh = f * h * 2 ** (cents / 1200.0)
        if fh < FS / 2 - 200:
            y += amp * np.sin(2 * np.pi * fh * t + rng.uniform(0, 2 * np.pi))
    attack = np.minimum(1.0, t / 0.045)
    release = np.clip((dur + 0.12 - t) / 0.12, 0.0, 1.0)
    env = attack * release                      # flat sustain between attack and release
    y *= env
    if trem is not None:
        y *= 1.0 + trem * np.sin(2 * np.pi * 5.2 * t + rng.uniform(0, 6.28))
    return y


def make_ir(seconds=3.2, pre=0.035):
    n = int(seconds * FS)
    t = np.arange(n) / FS
    decay = np.exp(-t / (seconds / 4.5))
    noise = rng.standard_normal(n) * decay
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(n, 1 / FS)
    rolloff = 1.0 / (1.0 + (freqs / 3200.0) ** 1.6)      # air absorption
    ir = np.fft.irfft(spec * rolloff, n)
    ir[: int(0.004 * FS)] = 0                            # direct-sound gap
    ir = np.concatenate([np.zeros(int(pre * FS)), ir])
    ir /= np.sqrt((ir ** 2).sum())
    return ir


def convolve(x, ir):
    n = len(x) + len(ir) - 1
    return np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(ir, n), n)


def render(events, total, trem_depth=0.06):
    dry = np.zeros(int((total + 0.5) * FS))
    for t0, dur, m in events:
        y = pipe(freq(m), dur, trem=trem_depth)
        i = int(t0 * FS)
        dry[i:i + len(y)] += y[: max(0, len(dry) - i)]
    dry += 0.35 * np.roll(dry, int(0.02 * FS))[: len(dry)]   # a hint of a doubled rank
    left = convolve(dry, make_ir())
    right = convolve(dry, make_ir(seconds=3.35))
    n = max(len(dry), len(left), len(right))
    d = np.pad(dry, (0, n - len(dry)))
    L = 0.35 * d + 0.75 * np.pad(left, (0, n - len(left)))
    R = 0.35 * d + 0.75 * np.pad(right, (0, n - len(right)))
    st = np.stack([L, R], axis=1)
    st /= (np.abs(st).max() + 1e-9)
    return st


def main():
    clip, sr_clip = sf.read("D:/BaiduNetdiskDownload/交响乐.mp3", dtype="float32", always_2d=True)
    if sr_clip != FS:
        clip = np.stack([np.interp(np.linspace(0, len(clip) - 1, int(len(clip) * FS / sr_clip)),
                                   np.arange(len(clip)), clip[:, ch]) for ch in (0, 1)], axis=1)
    clip = clip.astype(np.float32)

    ext = render(BASS + UPPER, TOTAL)
    rms_clip = float(np.sqrt((clip ** 2).mean()))
    rms_ext = float(np.sqrt((ext ** 2).mean()))
    ext = ext * (rms_clip / (rms_ext + 1e-12))
    sf.write(HERE + '/organ_v2_extension.wav', ext, FS)
    print("wrote organ_v2_extension.wav", round(len(ext) / FS, 2), "s")

    n = int(1.0 * FS)
    xf = np.linspace(0, 1, n)[:, None]
    joined = np.concatenate([clip[:-n], clip[-n:] * (1 - xf) + ext[:n] * xf, ext[n:]])
    peak = float(np.abs(joined).max())
    if peak > 0.99:
        joined *= 0.99 / peak
    sf.write(HERE + '/organ_v2_full.wav', joined, FS)
    print("wrote organ_v2_full.wav", round(len(joined) / FS, 2), "s",
          "| peak %.3f" % float(np.abs(joined).max()))

    # the transcription sketch, same instrument, for a fair A/B against the original
    x = cb.load_any(cb.CLIP)
    sal = salience(x, ((0, 1.0), (12, 0.15), (19, 0.08), (24, 0.05)))
    midi = np.arange(36, 89)[None, :]
    b = track(sal * (midi < 53), 0.15, 5)
    u = track(np.where(midi >= 53, sal, 0), 0.25, 3)
    sk = render(b + u, 30.0)
    sf.write(HERE + '/organ_v2_sketch.wav', sk, FS)
    print("wrote organ_v2_sketch.wav (transcription played on the same organ)")


main()
