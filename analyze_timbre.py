# -*- coding: utf-8 -*-
"""Timbre analysis of the 30 s piece: note envelopes, reverb, partials, width, spectral tilt.

Answers: are the tones sustained (organ/pad) or percussive with decay (bells/celesta/music box)?
How big is the reverb? Is the spectrum hollow (mid scoop)? How wide is the stereo image?
"""
import sys

import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLIP = "D:/BaiduNetdiskDownload/交响乐.mp3"
SR = 22050


def load():
    x, sr = sf.read(CLIP, dtype="float32", always_2d=True)
    if sr != SR:
        n = int(len(x) * SR / sr)
        idx = np.linspace(0, len(x) - 1, n)
        lo = np.floor(idx).astype(np.int64)
        hi = np.minimum(lo + 1, len(x) - 1)
        f = (idx - lo)[:, None]
        x = x[lo] * (1 - f) + x[hi] * f
        sr = SR
    return x


def band_env(x, lo, hi, hop=256, nfft=2048):
    mono = x.mean(axis=1) if x.ndim > 1 else x
    n = 1 + (len(mono) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    S = np.abs(np.fft.rfft(mono[idx] * np.hanning(nfft)[None, :], axis=1))
    freqs = np.fft.rfftfreq(nfft, 1 / SR)
    m = (freqs >= lo) & (freqs < hi)
    return S[:, m].sum(axis=1), hop / SR


def decay_fit(env, t, i0, i1, label):
    """Fit dB = a - t/tau over [i0,i1); report tau and dB drop."""
    seg = env[i0:i1]
    tt = t[i0:i1]
    db = 20 * np.log10(seg + 1e-12)
    db = db - db[0]
    A = np.vstack([np.ones_like(tt), -tt]).T
    coef, *_ = np.linalg.lstsq(A, db, rcond=None)
    tau = 1 / coef[1] if coef[1] > 0 else float("inf")
    print(f"  {label}: {tt[0]:.2f}-{tt[-1]:.2f}s  drop={db[-1]:.1f} dB  tau={tau:.2f} s "
          f"(T60≈{2.2*tau if np.isfinite(tau) else float('inf'):.1f} s)")
    return tau


def main():
    x = load()
    mono = x.mean(axis=1) if x.ndim > 1 else x
    dur = len(mono) / SR
    print(f"clip {dur:.2f}s, {x.shape[1] if x.ndim>1 else 1} ch")

    low, dt = band_env(x, 55, 220)
    mid, _ = band_env(x, 220, 800)
    high, _ = band_env(x, 800, 4000)
    t = np.arange(len(low)) * dt

    print("\n--- band energy share (mean over the clip) ---")
    tot = low.mean() + mid.mean() + high.mean()
    for nm, v in (("55-220 Hz (bass/drone)", low), ("220-800 (low-mid)", mid), ("800-4k (presence)", high)):
        print(f"  {nm}: {100*v.mean()/tot:5.1f}%")

    print("\n--- drone (55-220 Hz): flat or re-attacked? ---")
    seg = 20 * np.log10(low + 1e-12)
    q = np.percentile(seg, [5, 50, 95])
    print(f"  dB range p5/p50/p95 = {q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f}  (spread {q[2]-q[0]:.1f} dB)")
    reattack = np.sum(np.diff(seg) > 4.0)
    print(f"  frames with >4 dB upward jump: {reattack} (re-attacks)  of {len(seg)}")

    print("\n--- reverb tail after the last note (~26.9s -> 30s), upper band ---")
    i0 = int(27.2 / dt)
    decay_fit(high, t, i0, len(high) - 2, "upper band tail")
    decay_fit(mid, t, i0, len(mid) - 2, "low-mid tail")

    print("\n--- note envelope shapes: pick isolated upper-band peaks ---")
    h = 20 * np.log10(high + 1e-12)
    # local maxima of the upper-band envelope
    peaks = [i for i in range(2, len(h) - 2) if h[i] > h[i - 1] and h[i] >= h[i + 1] and h[i] > np.percentile(h, 90)]
    merged = []
    for p in peaks:
        if not merged or (p - merged[-1]) * dt > 0.35:
            merged.append(p)
    print(f"  {len(merged)} prominent upper-band onsets at: "
          f"{[round(t[p],2) for p in merged[:14]]}")
    for p in merged[:4]:
        j0, j1 = p, min(len(h) - 1, p + int(1.2 / dt))
        if j1 - j0 > 8:
            decay_fit(high, t, j0, j1, f"note @{t[p]:.2f}s")

    print("\n--- partial structure: strongest low peak = drone fundamental ---")
    nfft = 16384
    seg = mono[int(5.0 * SR): int(5.0 * SR) + nfft] * np.hanning(nfft)
    S = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(nfft, 1 / SR)
    m = (freqs > 60) & (freqs < 400)
    f0 = freqs[m][np.argmax(S[m])]
    print(f"  drone fundamental ≈ {f0:.1f} Hz  (midi {69+12*np.log2(f0/440):.1f})")
    print("  peaks up to 5 kHz relative to it:")
    out = []
    for k in range(1, 12):
        target = f0 * k
        idx = np.argmin(np.abs(freqs - target))
        win = slice(max(0, idx - 12), idx + 13)
        amp = S[win].max()
        out.append(f"{k}f:{20*np.log10(amp/(S[m].max())+1e-12):5.1f}dB")
    print("   " + "  ".join(out))

    print("\n--- 'hollowness' check: octave-band levels ---")
    bands = [(40, 90), (90, 180), (180, 350), (350, 700), (700, 1400), (1400, 2800),
             (2800, 5600), (5600, 11025)]
    nfft2, hop2 = 4096, 1024
    n2 = 1 + (len(mono) - nfft2) // hop2
    idx2 = np.arange(nfft2)[None, :] + hop2 * np.arange(n2)[:, None]
    S2 = np.abs(np.fft.rfft(mono[idx2] * np.hanning(nfft2)[None, :], axis=1))
    fr2 = np.fft.rfftfreq(nfft2, 1 / SR)
    lv = []
    for lo, hi in bands:
        m2 = (fr2 >= lo) & (fr2 < hi)
        lv.append(S2[:, m2].sum(axis=1).mean())
    lv = np.array(lv)
    db = 20 * np.log10(lv / lv.max() + 1e-12)
    for (lo, hi), d in zip(bands, db):
        print(f"  {lo:5d}-{hi:5d} Hz: {d:6.1f} dB")

    print("\n--- stereo image & modulation ---")
    if x.ndim > 1:
        L, R = x[:, 0], x[:, 1]
        c = float(np.corrcoef(L, R)[0, 1])
        mid = (L + R) / 2
        side = (L - R) / 2
        print(f"  L/R correlation {c:.3f} | side/mid energy {float((side**2).sum()/(mid**2).sum()):.3f}")
    env = 20 * np.log10(band_env(x, 800, 4000)[0] + 1e-12)
    env = env - env.mean()
    ac = np.correlate(env, env, mode="full")[len(env) - 1:]
    ac /= ac[0] + 1e-12
    for hz in (4, 5, 6, 7, 8):
        lag = int(round((1 / hz) / dt))
        print(f"  amplitude modulation at {hz} Hz: {ac[lag]:+.3f}")


main()
