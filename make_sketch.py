import os
# -*- coding: utf-8 -*-
"""Write the sketch transcription to MIDI and render a rough organ WAV for comparison.

Two layers: drone/bass (below C4) and upper line (C4 and up), as extracted from the clip.
The render is a toy additive organ; it exists so a human can check the transcription by ear.
"""
import sys

import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, HERE)

import compare_bgm as cb  # noqa: E402
from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo  # noqa: E402

sys.path.insert(0, HERE)
from transcribe_clip2 import salience, track  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))

OUT_MID = HERE + '/hidden_music_sketch.mid'
OUT_WAV = HERE + '/hidden_music_sketch.wav'
TOTAL = 30.0


def write_midi(bass, upper):
    mid = MidiFile(ticks_per_beat=480)
    tr = MidiTrack()
    mid.tracks.append(tr)
    tr.append(MetaMessage("set_tempo", tempo=bpm2tempo(57), time=0))
    events = []
    for t, d, m in bass:
        events.append((t, "on", m, 0))
        events.append((t + d, "off", m, 0))
    for t, d, m in upper:
        events.append((t, "on", m, 1))
        events.append((t + d, "off", m, 1))
    events.sort(key=lambda e: (e[0], e[1] == "on"))
    for ch in (0, 1):
        tr.append(Message("program_change", channel=ch, program=19, time=0))  # church organ
    last = 0.0
    for t, kind, m, ch in events:
        ticks = int(round((t - last) * 480 * 57 / 60))            # 57 BPM, 480 ticks per beat
        tr.append(Message("note_on" if kind == "on" else "note_off",
                          channel=ch, note=int(m), velocity=70 if kind == "on" else 0,
                          time=max(0, ticks)))
        last = t
    mid.save(OUT_MID)
    print("wrote", OUT_MID)
    back = MidiFile(OUT_MID)
    print("verify: midi length", round(back.length, 2), "s (clip is 30 s)")


def organ_tone(freq, dur, sr, amps=(1.0, 0.45, 0.25, 0.15, 0.08)):
    t = np.arange(int(dur * sr)) / sr
    y = np.zeros_like(t)
    for k, a in enumerate(amps, start=1):
        if freq * k < sr / 2:
            y += a * np.sin(2 * np.pi * freq * k * t)
    env = np.minimum(1.0, t / 0.06) * np.exp(-0.25 * t)
    return y * env


def render(bass, upper):
    sr = 22050
    buf = np.zeros(int((TOTAL + 2.0) * sr), dtype=np.float32)
    for t, d, m in list(bass) + list(upper):
        f = 440.0 * 2 ** ((m - 69) / 12)
        y = organ_tone(f, d + 0.35, sr)
        if m < 53:
            y *= 0.5
        i = int(t * sr)
        buf[i:i + len(y)] += y[: max(0, len(buf) - i)]
    buf /= (np.abs(buf).max() + 1e-9)
    sf.write(OUT_WAV, buf * 0.9, sr)
    print("wrote", OUT_WAV, round(len(buf) / sr, 1), "s")


def main():
    x = cb.load_any(cb.CLIP)
    sal = salience(x, ((0, 1.0), (12, 0.15), (19, 0.08), (24, 0.05)))
    midi = np.arange(36, 89)[None, :]
    bass = track(sal * (midi < 53), 0.15, 5)
    upper = track(np.where(midi >= 53, sal, 0), 0.25, 3)
    print(f"bass events {len(bass)} | upper events {len(upper)}")
    write_midi(bass, upper)
    render(bass, upper)


main()
