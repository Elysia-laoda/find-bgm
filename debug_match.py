import os
# -*- coding: utf-8 -*-
"""Debug harness for the chroma matcher: self-match, known-offset match, autocorrelation."""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, HERE)

import compare_bgm as cb  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))


def stats(name, C):
    norms = np.linalg.norm(C, axis=1)
    zero = float((norms < 1e-6).mean())
    print(f"{name}: shape={C.shape} mean_norm={norms.mean():.3f} zero_frames={zero:.2f}")
    pc = C.argmax(axis=1)
    hist = np.bincount(pc, minlength=12)
    print(f"  dominant pitch-class histogram: {hist.tolist()}")


def main():
    clip = cb.load_any(cb.CLIP)
    Cc = cb.chroma(clip)
    stats("clip chroma", Cc)

    slower = cb.speed(clip, 0.9)
    Cs = cb.chroma(slower)
    stats("clip@0.9 chroma", Cs)

    print("\n-- self match (identical) --")
    print("  match(Cc, Cc, [1.0]) =", cb.match(Cc, Cc, [1.0]))

    print("\n-- known offset: clip vs (1s silence + clip) --")
    pad = np.zeros(int(1.0 * cb.SR), dtype=np.float32)
    padded = np.concatenate([pad, clip])
    Cp = cb.chroma(padded)
    print("  match(Cc, Cp, [1.0]) =", cb.match(Cc, Cp, [1.0]), " (expect offset~10, high score)")

    print("\n-- same music, slower (should find ratio 0.9) --")
    print("  match(Cs, Cc, [0.9, 1.0, 1.1]) =", cb.match(Cs, Cc, [0.9, 1.0, 1.1]))

    print("\n-- raw frame-level similarity without centering (aligned) --")
    n = min(Cc.shape[0], Cs.shape[0])
    dots = (Cc[:n] * Cs[:n]).sum(axis=1)
    print(f"  mean cos-sim of aligned frames (0.9 vs 1.0 chroma lengths differ, rough): {dots.mean():.3f}")


if __name__ == "__main__":
    main()
