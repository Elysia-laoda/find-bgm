import os
# -*- coding: utf-8 -*-
"""v3b: same palette as v3, but with the measured pitch offset and the real bass layer.

Fixes from the diagnosis:
  * the source recording sits ~+43 cents sharp -> DETUNE the whole render
  * the original sustains a D#4 + E4 dyad (tonic + flat-2, the "unsettled" sound), not a single D#4
  * the upper line is kept, but the dyad now provides the real register floor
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
rng = np.random.default_rng(17)
DETUNE = 2 ** (43.0 / 1200)                 # +43 cents, measured against the source

PARTIALS = [(1.00, 0.42), (1.49, 0.26), (2.00, 1.00), (2.22, 0.14), (3.00, 0.72),
            (4.00, 0.52), (4.47, 0.22), (5.00, 0.28), (6.00, 0.18), (8.00, 0.10),
            (9.00, 0.06), (10.0, 0.06), (12.0, 0.05), (14.0, 0.045), (16.0, 0.035),
            (20.0, 0.030), (24.0, 0.022)]
LOW_PARTIALS = [(1.0, 1.0), (2.0, 0.32), (3.0, 0.14), (4.0, 0.07)]
DYAD_PARTIALS = [(1.0, 1.0), (1.49, 0.28), (2.0, 0.55), (2.22, 0.12), (3.0, 0.30),
                 (4.0, 0.18), (5.0, 0.10)]
LOW_LAYER = ((39, 0.75), (51, 0.95), (63, 0.70))          # D#2 / D#3 / D#4 (detuned below)
DYAD = ((63, 1.05), (64, 1.00))                            # D#4 + E4 sustained: the real bass layer

BANDS = [(40, 90, -46.2), (90, 180, -30.8), (180, 350, -9.1), (350, 700, -4.4),
         (700, 1400, 0.0), (1400, 2800, -14.3), (2800, 5600, -24.0), (5600, 11025, -21.8)]
CAL_DB = [1.3, 1.0, -3.9, 0.6, 0.0, -6.3, -2.1, 12.5]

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


def mfreq(m):
    return 440.0 * 2 ** ((m - 69) / 12) * DETUNE


def tone(f0, dur, partials=PARTIALS, jitter=0.004, sustain=False):
    n = int((dur + 0.4) * FS)
    t = np.arange(n) / FS
    y = np.zeros(n)
    for ratio, amp in partials:
        f = f0 * ratio * 2 ** (rng.uniform(-jitter, jitter))
        if f < FS / 2 - 300:
            y += amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    decay = np.ones_like(t) if sustain else np.exp(-t / 4.0)
    return y * np.minimum(1.0, t / 0.022) * decay * np.clip((dur + 0.30 - t) / 0.30, 0, 1)


def design_eq():
    freqs = np.fft.rfftfreq(1 << 15, 1 / FS)
    centres = np.array([np.sqrt(lo * hi) for lo, hi, _ in BANDS])
    levels = np.array([lv + cal for (_, _, lv), cal in zip(BANDS, CAL_DB)])
    return freqs, 10 ** (np.interp(np.log(np.maximum(freqs, 20)), np.log(centres), levels,
                                  left=-52, right=-18) / 20)


EQ_F, EQ_R = design_eq()


def apply_eq(x):
    n = len(x)
    f = np.fft.rfftfreq(n, 1 / FS)
    resp = np.interp(np.log(np.maximum(f, 20)), np.log(EQ_F[1:]), EQ_R[1:],
                     left=EQ_R[0], right=EQ_R[-1])
    return np.fft.irfft(np.fft.rfft(x, n) * resp, n)


def make_ir(t60=7.0, pre=0.04):
    tau = t60 / 6.91
    n = int(min(6.0, 4 * tau) * FS)
    t = np.arange(n) / FS
    noise = rng.standard_normal(n) * np.exp(-t / tau)
    spec = np.fft.rfft(noise)
    f = np.fft.rfftfreq(n, 1 / FS)
    noise = np.fft.irfft(spec / (1 + (f / 9000.0) ** 2), n)
    noise[: int(0.005 * FS)] = 0
    ir = np.concatenate([np.zeros(int(pre * FS)), noise])
    return ir / np.sqrt((ir ** 2).sum())


IR = make_ir()


def convolve(x, ir):
    n = len(x) + len(ir) - 1
    return np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(ir, n), n)


def render(events, total, bar_gain=None):
    dry = np.zeros(int((total + 1.0) * FS))
    for t0, dur, m in events:
        y = tone(mfreq(m), dur)
        i = int(t0 * FS)
        dry[i:i + len(y)] += y[: max(0, len(dry) - i)]
    for dm, amp in DYAD:                          # the D#4 + E4 dyad, sustained through
        y = tone(mfreq(dm), total, DYAD_PARTIALS, jitter=0.002, sustain=True) * amp
        dry[: len(y)] += y[: len(dry)]
    for m, amp in LOW_LAYER:
        y = tone(mfreq(m), total, LOW_PARTIALS, jitter=0.002, sustain=True) * amp
        dry[: len(y)] += y[: len(dry)]
    if bar_gain:
        centres = (np.arange(len(bar_gain)) + 0.5) * 3.15
        t = np.arange(len(dry)) / FS
        dry *= np.interp(t, centres, bar_gain)
    wet = convolve(dry, IR)[: len(dry)]
    return apply_eq(0.34 * dry + 0.90 * wet)


def bands_of(x):
    nfft, hop = 4096, 1024
    n = 1 + (len(x) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * np.hanning(nfft)[None, :], axis=1))
    f = np.fft.rfftfreq(nfft, 1 / FS)
    lv = np.array([S[:, (f >= lo) & (f < hi)].sum(axis=1).mean()
                   for lo, hi in [(40, 90), (90, 180), (180, 350), (350, 700), (700, 1400),
                                  (1400, 2800), (2800, 5600), (5600, 11025)]])
    return 20 * np.log10(lv / lv.max() + 1e-12)


def peaks(x, centre, win=0.6, n=6, lo=120, hi=3000):
    seg = x[int(centre * FS): int((centre + win) * FS)]
    seg = np.pad(seg, (0, max(0, 16384 - len(seg))))
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 16384))
    f = np.fft.rfftfreq(16384, 1 / FS)
    m = (f > lo) & (f < hi)
    picked = []
    for i in np.argsort(S[m])[::-1]:
        if all(abs(f[m][i] - p) > 30 for p in picked):
            picked.append(float(f[m][i]))
        if len(picked) >= n:
            break
    return sorted(picked)


def main():
    clip = cb.load_any(cb.CLIP)
    first = track(salience(clip))
    gen_first = render(first, 30.0)
    gen_cont = render(CONT_UPPER + [(t, d, m) for t, d, m in CONT_PEDAL], CONT_TOTAL,
                      bar_gain=BAR_GAIN)

    rms_c = float(np.sqrt((clip ** 2).mean()))
    rms_g = float(np.sqrt((gen_first ** 2).mean()))
    print(f"RMS original {rms_c:.4f} | generated {rms_g:.4f} -> matching levels")
    gen_first *= rms_c / (rms_g + 1e-12)
    gen_cont *= rms_c / (rms_g + 1e-12)

    print("\n=== same-instant spectra after the fix (original vs v3b) ===")
    for t in (5.2, 12.6, 24.3):
        print(f"t={t:5.2f}s")
        print("   original:", ", ".join(f"{v:6.1f}" for v in peaks(clip, t)))
        print("   v3b     :", ", ".join(f"{v:6.1f}" for v in peaks(gen_first, t)))

    bc, bg = bands_of(clip), bands_of(gen_first)
    print("\noctave-band deltas (generated - original):",
          " ".join(f"{b-a:+.1f}" for a, b in zip(bc, bg)))

    sf.write(HERE + '/v3b_first_half.wav', gen_first, FS)
    sf.write(HERE + '/v3b_continuation.wav', gen_cont, FS)
    n = int(1.0 * FS)
    xf = np.linspace(0, 1, n)
    full = np.concatenate([gen_first[:-n], gen_first[-n:] * (1 - xf) + gen_cont[:n] * xf, gen_cont[n:]])
    full *= 0.92 / (np.abs(full).max() + 1e-9)
    sf.write(HERE + '/v3b_full_generated.wav', full, FS)
    print(f"\nwrote v3b_full_generated.wav {len(full)/FS:.1f}s | peak {np.abs(full).max():.3f}")
    joined = np.concatenate([clip[:-n], clip[-n:] * (1 - xf) + gen_cont[:n] * xf, gen_cont[n:]])
    joined *= 0.92 / (np.abs(joined).max() + 1e-9)
    sf.write(HERE + '/v3b_original_plus_continuation.wav', joined, FS)
    print(f"wrote v3b_original_plus_continuation.wav {len(joined)/FS:.1f}s")


main()
