import os
# -*- coding: utf-8 -*-
"""Speech-robust re-check: mask frames whose pitch content is not stable/peaky, then re-match.

Narration over music corrupts chroma matching. Frames are scored by chroma peakiness
(max/mean over the 12 pitch classes); frames below a threshold taken from the music-only
clip are zeroed out in both signals, so only harmonically stable frames drive the match.
"""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, HERE)

import compare_bgm as cb  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))


def raw_chroma_and_peak(x, hop=cb.HOP, nfft=cb.NFFT, sr=cb.SR):
    if len(x) < nfft:
        x = np.pad(x, (0, nfft - len(x)))
    n = 1 + (len(x) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(nfft)[None, :]
    S = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    midi = 69 + 12 * np.log2(np.maximum(freqs, 1e-6) / 440.0)
    pc = np.mod(np.round(midi).astype(np.int64), 12)
    valid = (freqs > 55) & (freqs < 4000)
    C = np.zeros((n, 12), dtype=np.float32)
    for k in range(12):
        m = valid & (pc == k)
        if m.any():
            C[:, k] = S[:, m].sum(axis=1)
    rms = np.sqrt((x[idx] ** 2).mean(axis=1))
    C[rms < 0.005] = 0.0
    peak = C.max(axis=1) / (C.mean(axis=1) + 1e-9)
    return C, peak, rms


def normalized(C):
    C = np.log1p(C)
    return C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)


def match_masked(A, B, ratios, thresh):
    """Same as cb.match, but frames below the peakiness threshold are excluded."""
    keepA = A["peak"] > thresh
    best = (-9.9, None, None, None, None)
    for r in ratios:
        # time-scale B (peak + chroma together)
        n_new = max(2, int(round(B["C"].shape[0] / r)))
        idx = np.linspace(0, B["C"].shape[0] - 1, n_new)
        lo = np.floor(idx).astype(np.int64)
        hi = np.minimum(lo + 1, B["C"].shape[0] - 1)
        f = (idx - lo)[:, None]
        Bc = B["C"][lo] * (1 - f) + B["C"][hi] * f
        Bp = B["peak"][lo] * (1 - f[:, 0]) + B["peak"][hi] * f[:, 0]
        Ac = A["C"]
        Ta, Tb = Ac.shape[0], Bc.shape[0]
        if Tb < Ta:
            continue
        for k in range(12):
            Ak = np.roll(Ac, k, axis=1)
            num = np.zeros(Tb - Ta + 1)
            eA = np.zeros(Tb - Ta + 1)
            eB = np.zeros(Tb - Ta + 1)
            for j in range(Tb - Ta + 1):
                sl = slice(j, j + Ta)
                m = keepA & (Bp[sl] > thresh)
                a = Ak[m]
                b = Bc[sl][m]
                num[j] = float((a * b).sum())
                eA[j] = float((a ** 2).sum())
                eB[j] = float((b ** 2).sum())
            score = num / np.sqrt(eA * eB + 1e-12)
            j = int(np.argmax(score))
            if score[j] > best[0]:
                best = (float(score[j]), r, k, j, int(keepA.sum()))
    return best


def main():
    thresh = 3.0
    ratios = [0.9, 0.95, 1.0, 1.05, 1.1]
    clip = cb.load_any(cb.CLIP)
    news = cb.load_any(cb.NEWS)

    A = {}
    C, pk, _ = raw_chroma_and_peak(clip)
    A["C"], A["peak"] = normalized(C), pk
    print(f"clip: {C.shape[0]} frames, peakiness median={np.median(pk):.2f}, "
          f"frames above {thresh}: {(pk > thresh).mean()*100:.0f}%")

    B = {}
    C, pk, _ = raw_chroma_and_peak(news)
    B["C"], B["peak"] = normalized(C), pk
    print(f"news: {C.shape[0]} frames, frames above {thresh}: {(pk > thresh).mean()*100:.0f}%")

    # control: same music, sped up
    cls = {}
    C2, pk2, _ = raw_chroma_and_peak(cb.speed(clip, 1.1))
    cls["C"], cls["peak"] = normalized(C2), pk2
    r1 = match_masked(cls, A, ratios, thresh)
    print(f"[control-same] clip@1.1 vs clip -> score={r1[0]:.3f} ratio={r1[1]} key={r1[2]}")

    # control: unrelated (Beethoven sonata from Commons)
    ctrl = None
    try:
        api = ("https://commons.wikimedia.org/w/api.php?action=query&format=json&generator=search"
               "&gsrsearch=" + "sonata%20piano" + "&gsrnamespace=6&gsrlimit=5&prop=imageinfo&iiprop=url|mime")
        j = cb.get(api)
        pages = (j.get("query") or {}).get("pages") or {}
        for pg in pages.values():
            info = (pg.get("imageinfo") or [{}])[0]
            if info.get("url") and "ogg" in (info.get("mime") or ""):
                ctrl = cb.load_any(cb.get(info["url"], raw=True), is_bytes=True)
                break
    except Exception as exc:  # noqa: BLE001
        print("  commons failed:", type(exc).__name__, str(exc)[:60])
    if ctrl is not None:
        C3, pk3, _ = raw_chroma_and_peak(ctrl)
        Ctl = {"C": normalized(C3), "peak": pk3}
        r2 = match_masked(A, Ctl, ratios, thresh)
        print(f"[control-diff] clip vs unrelated -> score={r2[0]:.3f} ratio={r2[1]} key={r2[2]}")

    r3 = match_masked(A, B, ratios, thresh)
    print(f"[TEST-masked] clip vs news -> score={r3[0]:.3f} ratio={r3[1]} key={r3[2]} "
          f"offset={r3[3]} (= {r3[3]*0.1:.1f}s) keptA={r3[4]}")


main()
