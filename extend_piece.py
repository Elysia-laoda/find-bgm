import os
# -*- coding: utf-8 -*-
"""Compose and render a ~31 s continuation of the hidden-music piece, then join it to the clip.

Material follows the sketch transcription: drone on D# (E-flat), modal line using
D#/E/F#/A#/B/C# (E-flat minor with a flattened 2nd = Phrygian colour), 3/4 adagio (~57 BPM,
bar = 3.15 s), a soft middle section like the original, and a flat-2 -> tonic close.

Outputs (find-bgm\): hidden_music_extension.wav, hidden_music_extended_full.wav, hidden_music_extension.mid
"""
import sys

import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, HERE)

import compare_bgm as cb  # noqa: E402
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))

SR = 22050
BAR = 3.15            # 3/4 at 57 BPM
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# (start_s, dur_s, midi) — the continuation
BASS = [
    (0.0, 2 * BAR, 51),          # D#3
    (2 * BAR, 2 * BAR, 47),      # B2  (flat 6)
    (4 * BAR, 2 * BAR, 49),      # C#3 (flat 7)
    (6 * BAR, 4 * BAR, 51),      # D#3 held to the end
]
UPPER = [
    (0.0, 1.50, 76),             # E5  (flat 2)
    (1.50, 1.65, 75),            # D#5
    (3.15, 1.60, 73),            # C#5
    (4.75, 1.55, 71),            # B4
    (6.30, 1.60, 66),            # F#4
    (7.90, 1.55, 64),            # E4
    (9.45, 3.15, 63),            # D#4  + fifth below = organum pair
    (9.45, 3.15, 70),            # A#4
    (12.60, 3.15, 76),           # E5 held over the flat-7 bass
    (15.75, 1.50, 75),           # D#5
    (17.25, 1.65, 73),           # C#5
    (18.90, 1.60, 70),           # A#4
    (20.50, 1.55, 71),           # B4
    (22.05, 1.50, 73),           # C#5
    (23.55, 1.65, 75),           # D#5
    (25.20, 1.50, 76),           # E5 -> D#5 : flat-2 resolving to the tonic
    (26.70, 4.80, 75),           # final D#5
]
BAR_GAIN = [1.0, 0.95, 0.72, 0.52, 0.55, 0.70, 0.85, 0.95, 1.0, 1.0]   # soft middle, like the original
TOTAL = 10 * BAR


def freq(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def organ_tone(f, dur, amps=(1.0, 0.45, 0.25, 0.15, 0.08)):
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    for k, a in enumerate(amps, start=1):
        if f * k < SR / 2:
            y += a * np.sin(2 * np.pi * f * k * t)
    return y * np.minimum(1.0, t / 0.06) * np.exp(-0.25 * t)


def render(events, total):
    buf = np.zeros(int((total + 1.0) * SR), dtype=np.float64)
    for t0, dur, m in events:
        y = organ_tone(freq(m), dur + 0.4)
        i = int(t0 * SR)
        buf[i:i + len(y)] += y[: max(0, len(buf) - i)]
    # bar-level dynamic envelope (interpolated) + final fade
    centers = (np.arange(len(BAR_GAIN)) + 0.5) * BAR
    t = np.arange(len(buf)) / SR
    env = np.interp(t, centers, BAR_GAIN)
    fade = np.clip((total - t) / 2.5, 0.0, 1.0)
    return buf * env * fade


def write_midi(path):
    mid = MidiFile(ticks_per_beat=480)
    tr = MidiTrack()
    mid.tracks.append(tr)
    tr.append(MetaMessage("set_tempo", tempo=bpm2tempo(57), time=0))
    tr.append(Message("program_change", channel=0, program=19, time=0))
    events = []
    for t0, dur, m in BASS:
        events += [(t0, "on", m), (t0 + dur, "off", m)]
    for t0, dur, m in UPPER:
        events += [(t0, "on", m), (t0 + dur, "off", m)]
    events.sort(key=lambda e: (e[0], e[1] == "on"))
    last = 0.0
    for t0, kind, m in events:
        ticks = int(round((t0 - last) * 480 * 57 / 60))
        tr.append(Message("note_on" if kind == "on" else "note_off", note=m,
                          velocity=70 if kind == "on" else 0, time=max(0, ticks)))
        last = t0
    mid.save(path)
    print("wrote", path, "| verify length", round(MidiFile(path).length, 2), "s")


def main():
    ext = render(BASS + UPPER, TOTAL)
    clip = cb.load_any(cb.CLIP)
    # match loudness to the clip so the join is seamless
    rms_clip = float(np.sqrt((clip ** 2).mean()))
    rms_ext = float(np.sqrt((ext ** 2).mean()))
    ext = ext * (rms_clip / (rms_ext + 1e-12))
    peak = float(np.abs(np.concatenate([clip, ext])).max())
    if peak > 0.99:
        clip = clip * (0.99 / peak)
        ext = ext * (0.99 / peak)

    sf.write(HERE + '/hidden_music_extension.wav', ext, SR)
    print("wrote hidden_music_extension.wav", round(len(ext) / SR, 2), "s")

    # join: 1 s crossfade between the clip tail and the extension head
    n = int(1.0 * SR)
    xf = np.linspace(0, 1, n)
    joined = np.concatenate([clip[:-n], clip[-n:] * (1 - xf) + ext[:n] * xf, ext[n:]])
    sf.write(HERE + '/hidden_music_extended_full.wav', joined, SR)
    print("wrote hidden_music_extended_full.wav", round(len(joined) / SR, 2), "s")

    write_midi(HERE + '/hidden_music_extension.mid')

    print("\n--- the continuation I wrote (bar : notes) ---")
    for b in range(10):
        t0, t1 = b * BAR, (b + 1) * BAR
        us = [f"{NAMES[m % 12]}{m // 12 - 1}" for t, d, m in UPPER if t0 <= t < t1]
        bs = [f"{NAMES[m % 12]}{m // 12 - 1}" for t, d, m in BASS if t0 <= t < t1]
        print(f"  bar {b+1:2d}: bass={','.join(bs) or '-':10s} upper={' -> '.join(us) or '-'}")


main()
