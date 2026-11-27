import os
# -*- coding: utf-8 -*-
"""Validate the masked match: frame counts at the peak, score curve, scrambled-signal null."""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, HERE)

import compare_bgm as cb  # noqa: E402
import compare_masked as cm  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))

THRESH = 3.0


def masked_match_with_curve(A, B, ratios, thresh):
    """Like cm.match_masked but also returns the full score curve for the winning (r,k)."""
    keepA = A["peak"] > thresh
    best = (-9.9, None, None, None, None)
    best_curve = None
    best_counts = None
    for r in ratios:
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
            n_off = Tb - Ta + 1
            curve = np.zeros(n_off)
            counts = np.zeros(n_off, dtype=int)
            for j in range(n_off):
                sl = slice(j, j + Ta)
                m = keepA & (Bp[sl] > thresh)
                counts[j] = int(m.sum())
                a = Ak[m]
                b = Bc[sl][m]
                num = float((a * b).sum())
                eA = float((a ** 2).sum())
                eB = float((b ** 2).sum())
                curve[j] = num / np.sqrt(eA * eB + 1e-12)
            j = int(np.argmax(curve))
            if curve[j] > best[0]:
                best = (float(curve[j]), r, k, j, int(counts[j]))
                best_curve = curve
                best_counts = counts
    return best, best_curve, best_counts


def main():
    ratios = [0.95, 1.0, 1.05]
    clip = cb.load_any(cb.CLIP)
    news = cb.load_any(cb.NEWS)

    C, pk, _ = cm.raw_chroma_and_peak(clip)
    A = {"C": cm.normalized(C), "peak": pk}
    C, pk, _ = cm.raw_chroma_and_peak(news)
    B = {"C": cm.normalized(C), "peak": pk}

    best, curve, counts = masked_match_with_curve(A, B, ratios, THRESH)
    print(f"[peak] score={best[0]:.3f} ratio={best[1]} key={best[2]} offset={best[3]} "
          f"({best[3]*0.1:.1f}s) frames_used={best[4]}")

    if curve is not None:
        order = np.argsort(curve)[::-1]
        print("top-5 offsets: ", [(round(int(i) * 0.1, 1), round(float(curve[i]), 3), int(counts[i])) for i in order[:5]])
        print(f"curve stats: mean={curve.mean():.3f} std={curve.std():.3f} "
              f"p50={np.median(curve):.3f} p99={np.percentile(curve, 99):.3f} max={curve.max():.3f}")

    # null: scramble the clip's frame order (keeps chroma content, destroys temporal structure)
    rng = np.random.default_rng(7)
    perm = rng.permutation(A["C"].shape[0])
    A_shuf = {"C": A["C"][perm], "peak": A["peak"][perm]}
    nb, ncurve, _ = masked_match_with_curve(A_shuf, B, ratios, THRESH)
    print(f"[null-scrambled] score={nb[0]:.3f} ratio={nb[1]} offset={nb[3]} frames={nb[4]}")

    # null 2: compare clip against a late window of the news audio only
    for a, b in ((35, 65), (80, 110), (120, 150)):
        seg = news[int(a * cb.SR):int(b * cb.SR)]
        C, pk, _ = cm.raw_chroma_and_peak(seg)
        Bseg = {"C": cm.normalized(C), "peak": pk}
        rb, _, _ = masked_match_with_curve(A, Bseg, [1.0], THRESH)
        print(f"[seg {a}-{b}s] score={rb[0]:.3f} frames={rb[4]}")


main()
