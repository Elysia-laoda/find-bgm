import os
# -*- coding: utf-8 -*-
"""Local MusicGen (CPU) continuation of the clip — no accounts, no cloud.

Tries the continuation mode first (audio prompt = decoder prefix), falls back to
melody/plain conditioning, and finally to text-to-music if nothing else works.
"""
import sys
import time

import numpy as np
import soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLIP = "D:/BaiduNetdiskDownload/交响乐.mp3"
OUT = HERE + '/musicgen_extend.wav'
MODEL = "facebook/musicgen-small"
TARGET_SR = 32000
NEW_SECONDS = 20.0
PROMPT = ("solemn pipe organ requiem, slow adagio, 3/4 time, modal, sustained drone bass, "
          "renaissance sacred, church acoustics, instrumental, no drums, no vocals")


def log(*a):
    print(*a, flush=True)


def resample(x, sr, target):
    if sr == target:
        return x
    n = int(len(x) * target / sr)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype("float32")


def main():
    t0 = time.time()
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    log("torch", torch.__version__, "| threads", torch.get_num_threads())

    proc = AutoProcessor.from_pretrained(MODEL)
    model = MusicgenForConditionalGeneration.from_pretrained(MODEL)
    model.eval()
    log("loaded in %.0fs" % (time.time() - t0))

    x, sr = sf.read(CLIP, dtype="float32", always_2d=True)
    x = resample(x.mean(axis=1), sr, TARGET_SR)
    log("prompt audio %.1fs" % (len(x) / TARGET_SR))

    base = proc(audio=x, sampling_rate=TARGET_SR, text=[PROMPT], padding=True, return_tensors="pt")
    n_tokens = int(NEW_SECONDS * 50)

    variants = [
        ("continuation", dict(kwargs=dict(continuation=True))),
        ("audio-prompt", dict(kwargs={})),
        ("text-only", dict(text_only=True)),
    ]
    for name, opt in variants:
        try:
            t1 = time.time()
            with torch.no_grad():
                if opt.get("text_only"):
                    only_text = proc(text=[PROMPT], return_tensors="pt")
                    out = model.generate(**only_text, max_new_tokens=n_tokens,
                                         do_sample=True, guidance_scale=3.0)
                else:
                    out = model.generate(**base, max_new_tokens=n_tokens,
                                         do_sample=True, guidance_scale=3.0, **opt["kwargs"])
            wav = out[0, 0].cpu().numpy().astype("float32")
            sf.write(OUT, wav, TARGET_SR)
            log(f"[{name}] ok in {time.time()-t1:.0f}s -> {OUT} {len(wav)/TARGET_SR:.1f}s")
            return
        except Exception as exc:  # noqa: BLE001
            log(f"[{name}] failed: {type(exc).__name__}: {str(exc)[:200]}")
    log("all variants failed")


main()
