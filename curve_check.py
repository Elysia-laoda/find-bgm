import os
# -*- coding: utf-8 -*-
"""Score curve over the whole news audio + a genre-matched negative control (chant/organ).

Uses only the validated full-frame normalized chroma correlation (the masking variant failed
its own controls and is not used here).
"""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, HERE)

import compare_bgm as cb  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))


def curve_for(A, B, ratio=1.0, key=0):
    B2 = cb.resample_chroma(B, ratio)
    B0 = B2 - B2.mean(axis=0, keepdims=True)
    A0 = np.roll(A - A.mean(axis=0, keepdims=True), key, axis=1)
    Ta, Tb = A0.shape[0], B0.shape[0]
    energy = (B0 ** 2).sum(axis=1)
    csum = np.concatenate([[0.0], np.cumsum(energy)])
    eB = csum[Ta:] - csum[:-Ta]
    num = np.zeros(Tb - Ta + 1)
    for d in range(12):
        num += np.correlate(B0[:, d], A0[:, d], mode="valid")
    return num / np.sqrt(float((A0 ** 2).sum()) * eB + 1e-12)


def main():
    clip = cb.load_any(cb.CLIP)
    news = cb.load_any(cb.NEWS)
    Cc = cb.chroma(clip)
    Cn = cb.chroma(news)

    sc = curve_for(Cc, Cn, 1.0, 0)
    print(f"unmasked curve (ratio=1, key=0): n_offsets={len(sc)} peak={sc.max():.3f} "
          f"mean={sc.mean():.3f} std={sc.std():.3f} p95={np.percentile(sc, 95):.3f}")
    print("curve at 10s steps:")
    for k in range(0, len(sc), 100):
        print(f"   t={k*0.1:6.1f}s  score={sc[k]:.3f}")

    # genre-matched negative control: a chant / organ recording from Commons
    for q in ("gregorian chant", "organ chorale", "requiem mass"):
        try:
            api = ("https://commons.wikimedia.org/w/api.php?action=query&format=json&generator=search"
                   "&gsrsearch=" + q.replace(" ", "%20") +
                   "&gsrnamespace=6&gsrlimit=5&prop=imageinfo&iiprop=url|mime")
            j = cb.get(api)
            pages = (j.get("query") or {}).get("pages") or {}
            target = None
            for pg in pages.values():
                info = (pg.get("imageinfo") or [{}])[0]
                if info.get("url") and "ogg" in (info.get("mime") or ""):
                    target = (pg.get("title"), info["url"])
                    break
            if not target:
                print(f"[genre-ctrl] '{q}': no audio found")
                continue
            x = cb.load_any(cb.get(target[1], raw=True), is_bytes=True)
            Co = cb.chroma(x)
            best = cb.match(Cc, Co, [0.9, 0.95, 1.0, 1.05, 1.1])
            print(f"[genre-ctrl] clip vs '{target[0]}' -> score={best[0]:.3f} ratio={best[1]} "
                  f"key={best[2]} ({len(x)/cb.SR:.0f}s)")
        except Exception as exc:  # noqa: BLE001
            print(f"[genre-ctrl] '{q}' failed: {type(exc).__name__} {str(exc)[:60]}")


main()
