import os
# -*- coding: utf-8 -*-
"""Verify the MusicGen continuation and build "original clip + AI continuation" (v4).

Checks: does the 10 s prompt region in the output match the clip's tail? How does the generated
part's octave-band profile compare with the original? Then joins them with a 1 s crossfade.
"""
import sys

import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, HERE)

import compare_bgm as cb  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))

GEN = HERE + '/musicgen_continuation.wav'
OUT = HERE + '/v4_original_plus_ai_continuation.wav'
PROMPT_LEN = 10.0
FS = 22050
BANDS = [(40, 90), (90, 180), (180, 350), (350, 700), (700, 1400), (1400, 2800),
         (2800, 5600), (5600, 11025)]


def to_mono_22050(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != FS:
        n = int(len(x) * FS / sr)
        idx = np.linspace(0, len(x) - 1, n)
        lo = np.floor(idx).astype(np.int64)
        hi = np.minimum(lo + 1, len(x) - 1)
        f = (idx - lo).astype("float32")
        x = (x[lo] * (1 - f) + x[hi] * f).astype("float32")
    return x


def bands(x):
    nfft, hop = 4096, 1024
    n = 1 + (len(x) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * np.hanning(nfft)[None, :], axis=1))
    f = np.fft.rfftfreq(nfft, 1 / FS)
    lv = np.array([S[:, (f >= lo) & (f < hi)].sum(axis=1).mean() for lo, hi in BANDS])
    return 20 * np.log10(lv / lv.max() + 1e-12)


def main():
    clip = cb.load_any(cb.CLIP)
    gen = to_mono_22050(GEN)
    print(f"clip {len(clip)/FS:.1f}s | musicgen output {len(gen)/FS:.1f}s")

    prompt = gen[: int(PROMPT_LEN * FS)]
    tail = clip[-int(PROMPT_LEN * FS):]
    m = cb.match(cb.chroma(tail), cb.chroma(gen), [0.95, 1.0, 1.05])
    print(f"prompt-region check: clip tail vs output -> score={m[0]:.3f} "
          f"(1.0 = identical audio)")
    print("  (the output is expected to START with the clip's last 10 s)")

    ai = gen[int(PROMPT_LEN * FS):]
    bc, ba = bands(clip), bands(ai)
    print("\noctave bands: original vs AI-generated part")
    for (lo, hi), a, b in zip(BANDS, bc, ba):
        print(f"   {lo:5d}-{hi:5d}:  original {a:6.1f}   AI {b:6.1f}   Δ {b-a:+.1f}")

    prev = cb.chroma(tail)
    cur = cb.chroma(ai)
    h_prev = prev.sum(axis=0)
    h_cur = cur.sum(axis=0)
    h_prev /= h_prev.sum()
    h_cur /= h_cur.sum()
    print(f"\npitch-class similarity (clip tail vs AI part): "
          f"cosine={float((h_prev*h_cur).sum()/np.sqrt((h_prev**2).sum()*(h_cur**2).sum())):.3f}")

    rms_c = float(np.sqrt((clip ** 2).mean()))
    rms_a = float(np.sqrt((ai ** 2).mean()))
    ai = ai * (rms_c / (rms_a + 1e-12))
    n = int(1.0 * FS)
    xf = np.linspace(0, 1, n)
    full = np.concatenate([clip[:-n], clip[-n:] * (1 - xf) + ai[:n] * xf, ai[n:]])
    full *= 0.92 / (np.abs(full).max() + 1e-9)
    sf.write(OUT, full, FS)
    print(f"\nwrote {OUT} {len(full)/FS:.1f}s | peak {np.abs(full).max():.3f}")
    sf.write(HERE + '/v4_ai_continuation_only.wav', ai, FS)
    print("wrote v4_ai_continuation_only.wav %.1fs" % (len(ai) / FS))


main()
