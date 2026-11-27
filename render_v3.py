import os
# -*- coding: utf-8 -*-
"""v3: rebuild the whole piece in the measured palette — bell-like partials, low-cut EQ,
long reverb, mono — playing the transcribed first 30 s plus the continuation, joined.

The instrument is designed from measurements of the original (partial ratios 1/1.49/2/3/4/4.47,
octave-band curve, ~7 s reverb, no content below ~180 Hz, mono).
"""
import sys

import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, HERE)

import compare_bgm as cb  # noqa: E402
from extract_melody_v3 import salience, track  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))

FS = 22050
rng = np.random.default_rng(11)

# measured partials: (ratio, amplitude) — includes the inharmonic bell partials
PARTIALS = [(1.00, 0.42), (1.49, 0.26), (2.00, 1.00), (2.22, 0.14), (3.00, 0.72),
            (4.00, 0.52), (4.47, 0.22), (5.00, 0.28), (6.00, 0.18), (8.00, 0.10),
            (9.00, 0.06), (10.0, 0.06), (12.0, 0.05), (14.0, 0.045), (16.0, 0.035),
            (20.0, 0.030), (24.0, 0.022)]
LOW_PARTIALS = [(1.0, 1.0), (2.0, 0.32), (3.0, 0.14), (4.0, 0.07)]
LOW_LAYER = ((39, 0.45), (51, 0.55), (63, 0.50))     # D#2 / D#3 / D#4, the measured low content

# octave-band target from the analysis (dB relative to the 700-1400 Hz band)
BANDS = [(40, 90, -46.2), (90, 180, -30.8), (180, 350, -9.1), (350, 700, -4.4),
         (700, 1400, 0.0), (1400, 2800, -14.3), (2800, 5600, -24.0), (5600, 11025, -21.8)]
# calibration: the instrument is not spectrally flat, so the applied curve is the measured
# target minus the residual error seen in the previous render (measured, not guessed)
CAL_DB = [1.3, 1.0, -3.9, 0.6, 0.0, -6.3, -2.1, 12.5]

# continuation, same gestures as before but moved into the original's register
CONT_UPPER = [
    (0.00, 1.50, 76), (1.50, 1.65, 75), (3.15, 1.60, 73), (4.75, 1.55, 71),
    (6.30, 1.60, 78), (7.90, 1.55, 76), (9.45, 3.15, 75), (9.45, 3.15, 82),
    (12.60, 3.15, 76), (15.75, 1.50, 75), (17.25, 1.65, 73), (18.90, 1.60, 82),
    (20.50, 1.55, 83), (22.05, 1.50, 85), (23.55, 1.65, 87), (25.20, 1.50, 88),
    (26.70, 4.80, 87),
]
CONT_PEDAL = [(0.0, 6.3, 63), (6.3, 6.3, 59), (12.6, 6.3, 61), (18.9, 12.6, 63)]
CONT_TOTAL = 31.5
BAR_GAIN = [1.0, 0.95, 0.72, 0.52, 0.55, 0.70, 0.85, 0.95, 1.0, 1.0]


def midi_freq(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tone(f0, dur):
    n = int((dur + 0.4) * FS)
    t = np.arange(n) / FS
    y = np.zeros(n)
    for ratio, amp in PARTIALS:
        f = f0 * ratio * 2 ** (rng.uniform(-0.004, 0.004))
        if f < FS / 2 - 300:
            y += amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    attack = np.minimum(1.0, t / 0.022)
    decay = np.exp(-t / 4.0)                     # slow decay; the long reverb keeps it flat
    release = np.clip((dur + 0.30 - t) / 0.30, 0.0, 1.0)
    return y * attack * decay * release


def design_eq():
    freqs = np.fft.rfftfreq(1 << 15, 1 / FS)
    centres = np.array([np.sqrt(lo * hi) for lo, hi, _ in BANDS])
    levels = np.array([lv + cal for (_, _, lv), cal in zip(BANDS, CAL_DB)])
    lf = np.log(np.maximum(freqs, 20))
    resp_db = np.interp(lf, np.log(centres), levels, left=-52, right=-18)
    return freqs, 10 ** (resp_db / 20)


EQ_F, EQ_R = design_eq()


def apply_eq(x):
    n = len(x)
    spec = np.fft.rfft(x, n)
    f = np.fft.rfftfreq(n, 1 / FS)
    resp = np.interp(np.log(np.maximum(f, 20)), np.log(EQ_F[1:]), EQ_R[1:], left=EQ_R[0], right=EQ_R[-1])
    return np.fft.irfft(spec * resp, n)


def make_ir(t60=7.0, pre=0.04):
    tau = t60 / 6.91
    n = int(min(6.0, 4 * tau) * FS)
    t = np.arange(n) / FS
    noise = rng.standard_normal(n) * np.exp(-t / tau)
    spec = np.fft.rfft(noise)
    f = np.fft.rfftfreq(n, 1 / FS)
    noise = np.fft.irfft(spec / (1 + (f / 9000.0) ** 2), n)      # soft highs, like a hall
    noise[: int(0.005 * FS)] = 0
    ir = np.concatenate([np.zeros(int(pre * FS)), noise])
    return ir / np.sqrt((ir ** 2).sum())


IR = make_ir()


def convolve(x, ir):
    n = len(x) + len(ir) - 1
    return np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(ir, n), n)


def low_tone(f0, dur):
    n = int((dur + 0.5) * FS)
    t = np.arange(n) / FS
    y = np.zeros(n)
    for ratio, amp in LOW_PARTIALS:
        if f0 * ratio < FS / 2 - 200:
            y += amp * np.sin(2 * np.pi * f0 * ratio * t)
    return y * np.minimum(1.0, t / 0.5) * np.clip((dur + 0.4 - t) / 0.4, 0.0, 1.0)


def render(events, total, pedal=None, bar_gain=None):
    dry = np.zeros(int((total + 1.0) * FS))
    for t0, dur, m in events:
        y = tone(midi_freq(m), dur)
        i = int(t0 * FS)
        dry[i:i + len(y)] += y[: max(0, len(dry) - i)]
    if pedal:
        for t0, dur, m in pedal:
            y = tone(midi_freq(m), dur)
            y *= 0.45
            i = int(t0 * FS)
            dry[i:i + len(y)] += y[: max(0, len(dry) - i)]
    # a quiet sustained low layer: the original keeps ~-46/-31 dB in 40-180 Hz
    for m, amp in LOW_LAYER:
        y = low_tone(midi_freq(m), total) * amp
        dry[: len(y)] += y[: len(dry)]
    if bar_gain:
        centres = (np.arange(len(bar_gain)) + 0.5) * 3.15
        t = np.arange(len(dry)) / FS
        dry *= np.interp(t, centres, bar_gain)
    wet = convolve(dry, IR)[: len(dry)]
    mix = 0.34 * dry + 0.90 * wet                # reverb-dominant, like the original
    mix = apply_eq(mix)                          # the measured hollowness
    return mix


def octave_levels(x):
    nfft, hop = 4096, 1024
    n = 1 + (len(x) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * np.hanning(nfft)[None, :], axis=1))
    f = np.fft.rfftfreq(nfft, 1 / FS)
    lv = []
    for lo, hi in [(40, 90), (90, 180), (180, 350), (350, 700), (700, 1400), (1400, 2800),
                   (2800, 5600), (5600, 11025)]:
        m = (f >= lo) & (f < hi)
        lv.append(S[:, m].sum(axis=1).mean())
    lv = np.array(lv)
    return 20 * np.log10(lv / lv.max() + 1e-12)


def main():
    clip = cb.load_any(cb.CLIP)                  # mono 22050
    hc = octave_levels(clip)

    sal = salience(clip)
    first = track(sal)
    print(f"transcribed first 30 s: {len(first)} notes")
    gen_first = render(first, 30.0)

    gen_cont = render(CONT_UPPER, CONT_TOTAL, pedal=CONT_PEDAL, bar_gain=BAR_GAIN)
    he = octave_levels(gen_first)

    rms_c = float(np.sqrt((clip ** 2).mean()))
    rms_g = float(np.sqrt((gen_first ** 2).mean()))
    print(f"RMS: original {rms_c:.4f} | generated first half {rms_g:.4f}")
    gen_first *= rms_c / (rms_g + 1e-12)
    gen_cont *= rms_c / (rms_g + 1e-12)

    print("octave-band match (dB, relative to the 700-1400 Hz band):")
    for (lo, hi), a, b in zip([(40, 90), (90, 180), (180, 350), (350, 700), (700, 1400),
                               (1400, 2800), (2800, 5600), (5600, 11025)], hc, he):
        print(f"   {lo:5d}-{hi:5d}:  original {a:6.1f}   generated {b:6.1f}   Δ {b-a:+.1f}")

    sf.write(HERE + '/v3_first_half_generated.wav', gen_first, FS)
    sf.write(HERE + '/v3_continuation.wav', gen_cont, FS)

    n = int(1.0 * FS)
    xf = np.linspace(0, 1, n)
    full = np.concatenate([gen_first[:-n], gen_first[-n:] * (1 - xf) + gen_cont[:n] * xf,
                           gen_cont[n:]])
    full *= 0.92 / (np.abs(full).max() + 1e-9)
    sf.write(HERE + '/v3_full_generated.wav', full, FS)
    print(f"wrote v3_full_generated.wav {len(full)/FS:.1f} s | peak {np.abs(full).max():.3f}")

    joined = np.concatenate([clip[:-n], clip[-n:] * (1 - xf) + gen_cont[:n] * xf, gen_cont[n:]])
    joined *= 0.92 / (np.abs(joined).max() + 1e-9)
    sf.write(HERE + '/v3_original_plus_continuation.wav', joined, FS)
    print(f"wrote v3_original_plus_continuation.wav {len(joined)/FS:.1f} s")


main()
