import os
# -*- coding: utf-8 -*-
"""MusicGen continuation, take 2: attach the EnCodec audio encoder so the clip really is the
decoder prompt (the first attempt failed because raw input_values were fed instead of features).
"""
import sys
import time

import numpy as np
import soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLIP = "D:/BaiduNetdiskDownload/交响乐.mp3"
OUT = HERE + '/musicgen_continuation.wav'
MODEL = "facebook/musicgen-small"
ENCODEC = "facebook/encodec_32khz"
SR = 32000
PROMPT_SECONDS = 10.0      # MusicGen's decoder context is 30 s total (1500 tokens):
                          # prompt + generated must fit, so keep the prompt short
NEW_SECONDS = 19.0
PROMPT = ("solemn bell-like requiem in E-flat minor, slow adagio, 3/4, hollow high register, "
          "long hall reverb, modal, instrumental, no drums, no vocals")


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
    from transformers import AutoProcessor, EncodecModel, MusicgenForConditionalGeneration, MusicgenProcessor
    log("torch", torch.__version__)

    enc = EncodecModel.from_pretrained(ENCODEC)
    proc = AutoProcessor.from_pretrained(MODEL)
    try:
        proc = MusicgenProcessor.from_pretrained(MODEL, audio_encoder=enc)
        log("processor with audio_encoder ready")
    except Exception as exc:  # noqa: BLE001
        log("processor override failed, using default:", str(exc)[:120])
    model = MusicgenForConditionalGeneration.from_pretrained(MODEL)
    model.eval()
    log("loaded in %.0fs" % (time.time() - t0))

    x, sr = sf.read(CLIP, dtype="float32", always_2d=True)
    x = resample(x.mean(axis=1), sr, SR)
    x = x[-int(PROMPT_SECONDS * SR):]          # the tail of the clip, so the AI continues it
    log("prompt audio %.1fs (from the end of the clip)" % (len(x) / SR))
    inputs = proc(audio=x, sampling_rate=SR, text=[PROMPT], return_tensors="pt")
    log("input keys:", {k: tuple(v.shape) for k, v in inputs.items() if hasattr(v, "shape")})

    t1 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=int(NEW_SECONDS * 50),
                             do_sample=True, guidance_scale=3.0)
    wav = out[0, 0].cpu().numpy().astype("float32")
    sf.write(OUT, wav, SR)
    log(f"generated in {time.time()-t1:.0f}s -> {OUT} {len(wav)/SR:.1f}s")


main()
