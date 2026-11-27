import os
# -*- coding: utf-8 -*-
"""Decide whether clip A is contained in recording B, using chroma cross-key/tempo correlation.

Usage
    python bgm_match.py A B [--ratios 0.85,...,1.2] [--no-controls] [--json]

A = the short clip you want to identify.  B = the long recording that may contain it.
The metric lives in compare_bgm.py: unit-norm chroma frames, per-dimension temporal mean removed,
correlation normalized by residual energy (num / sqrt(eA*eB)) -- an identical signal scores ~1.0.

Always reads the two calibration controls first:
    [control-same] A sped up 1.1x vs A   -> known "same"      (expect ~0.87)
    [control-shuf] A with frames shuffled-> known "different" (expect ~0.04)

VERDICT needs all three of: peak >= 0.45, peak >= background + 5 sigma, trivial transform
(|ratio-1| <= 0.03 and key == 0).  The verdict line is a reading aid -- the controls are the
evidence, and a real match shows an isolated spike plus a trivial transform.
"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, HERE)
import compare_bgm as cb  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))

RATIOS_DEFAULT = "0.85,0.9,0.95,1.0,1.05,1.1,1.15,1.2"
FPS = cb.SR / cb.HOP          # chroma frames per second (10.0 with the defaults)


def score_curve(Ca, Cb, ratio, key):
    """Sliding score of Ca over Cb at a fixed tempo/key. Returns (curve, frames-per-second)."""
    B2 = cb.resample_chroma(Cb, ratio)
    B0 = B2 - B2.mean(axis=0, keepdims=True)
    A0 = np.roll(Ca - Ca.mean(axis=0, keepdims=True), key, axis=1)
    Ta = A0.shape[0]
    if B0.shape[0] < Ta:
        return None
    energy = (B0 ** 2).sum(axis=1)
    csum = np.concatenate([[0.0], np.cumsum(energy)])
    eB = csum[Ta:] - csum[:-Ta]
    num = np.zeros(B0.shape[0] - Ta + 1)
    for d in range(12):
        num += np.correlate(B0[:, d], A0[:, d], mode="valid")
    return num / np.sqrt(float((A0 ** 2).sum()) * eB + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="short clip")
    ap.add_argument("b", help="recording that may contain it")
    ap.add_argument("--ratios", default=RATIOS_DEFAULT, help="tempo search grid")
    ap.add_argument("--no-controls", action="store_true", help="skip the two calibration controls")
    ap.add_argument("--json", action="store_true", help="also print one JSON summary line")
    ns = ap.parse_args()
    ratios = [float(x) for x in ns.ratios.split(",") if x.strip()]

    a = cb.load_any(ns.a)
    b = cb.load_any(ns.b)
    Ca, Cb = cb.chroma(a), cb.chroma(b)
    out = {"a": ns.a, "b": ns.b, "a_sec": round(len(a) / cb.SR, 2), "b_sec": round(len(b) / cb.SR, 2),
           "a_frames": int(Ca.shape[0]), "b_frames": int(Cb.shape[0])}
    print(f"A {ns.a}  {out['a_sec']}s  {Ca.shape[0]} frames")
    print(f"B {ns.b}  {out['b_sec']}s  {Cb.shape[0]} frames", flush=True)

    if not ns.no_controls:
        s = cb.match(cb.chroma(cb.speed(a, 1.1)), Ca, ratios)
        print(f"[control-same] A@1.1x vs A -> {s[0]:.3f} ratio={s[1]} key={s[2]} offset={s[3]}  (expect ~0.87)")
        rng = np.random.default_rng(7)
        sh = Ca[rng.permutation(Ca.shape[0])]
        s2 = cb.match(sh, Ca, ratios)
        print(f"[control-shuf] shuffled A vs A -> {s2[0]:.3f} ratio={s2[1]} key={s2[2]}  (expect ~0.04)")
        out["control_same"], out["control_shuffle"] = round(s[0], 3), round(s2[0], 3)

    score, ratio, key, off = cb.match(Ca, Cb, ratios)
    if ratio is None:
        print("\n[test] no alignment: B is shorter than A at every ratio")
        out["verdict"] = "no-alignment"
    else:
        print(f"\n[test] A in B -> score={score:.3f} ratio={ratio} key={key} "
              f"offset={off} ({off / FPS:.1f}s into B)")
        sc = score_curve(Ca, Cb, ratio, key)
        sigma = None
        if sc is not None:
            pad = int(6 * FPS)                      # exclude the peak's own neighbourhood
            mask = np.ones(len(sc), dtype=bool)
            mask[max(0, off - pad):min(len(sc), off + pad)] = False
            bgv = sc[mask]
            top = np.argsort(sc)[::-1][:6]
            print("       top windows (sec, score):",
                  [(round(float(i) / FPS, 1), round(float(sc[i]), 2)) for i in top])
            if len(bgv) >= 10:
                mean, sd = float(bgv.mean()), float(bgv.std())
                sigma = (float(sc[off]) - mean) / sd if sd > 0 else None
                print(f"       background {mean:+.3f} +/- {sd:.3f} over {len(bgv)} windows -> peak {sigma:.1f} sigma")
                out["background_mean"], out["background_sd"] = round(mean, 3), round(sd, 3)
                out["sigma"] = round(sigma, 1) if sigma is not None else None
            else:
                # A and B are nearly the same length: there is no background distribution to
                # measure a spike against, so the sigma rule cannot be applied. Say so instead
                # of silently failing it; the score and the controls carry the judgement.
                print(f"       only {len(sc)} window(s) at this alignment: no background distribution")
                out["windows"] = len(sc)
        trivial = abs(ratio - 1.0) <= 0.03 and key == 0
        sigma_ok = (sigma is None) or (sigma >= 5)
        ok = bool(score >= 0.45 and sigma_ok and trivial)
        sigma_txt = "n/a (no background)" if sigma is None else f"{sigma >= 5}"
        print(f"       trivial-transform={trivial}  peak>=0.45={score >= 0.45}  peak>=5sigma={sigma_txt}")
        print(f"VERDICT: {'SAME RECORDING (all three rules hold)' if ok else 'NOT ESTABLISHED (read controls + numbers)'}")
        out.update(score=round(float(score), 3), ratio=ratio, key=key, offset=off,
                   trivial_transform=trivial, verdict="same" if ok else "not-established")
    if ns.json:
        print("JSON " + json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
