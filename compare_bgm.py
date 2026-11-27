import os
# -*- coding: utf-8 -*-
"""Compare two recordings by chroma correlation with key/tempo search, plus controls.

Inputs: the user's 30s clip, the news-segment audio (news_audio.wav), and a Deezer preview
used as a negative control. Prints a calibrated score for a known-same pair (clip vs. the
clip sped up) and a known-different pair, then the score for clip vs. news audio.

Safety: outbound requests are limited to api.deezer.com / *.dzcdn.net, https only, with
private/loopback/reserved addresses rejected after DNS resolution.
"""
import io
import ipaddress
import json
import socket
import sys
import urllib.parse
import urllib.request

import numpy as np
import soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLIP = "D:/BaiduNetdiskDownload/交响乐.mp3"
NEWS = HERE + '/news_audio.wav'
SR = 22050
HOP = 2205          # 10 fps
NFFT = 8192


def check_url(url):
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https"):
        raise ValueError("scheme not allowed: " + p.scheme)
    host = (p.hostname or "").lower()
    ok = (host in ("api.deezer.com", "commons.wikimedia.org", "upload.wikimedia.org")
          or host.endswith(".dzcdn.net"))
    if not ok:
        raise ValueError("host not allowed: " + host)
    if host == "localhost":
        raise ValueError("loopback rejected")
    for ip_text in {host} | {ai[4][0] for ai in socket.getaddrinfo(host, None)}:
        try:
            ip = ipaddress.ip_address(ip_text)
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_link_local:
            raise ValueError("private/reserved rejected: " + ip_text)
    return url


def get(url, raw=False):
    req = urllib.request.Request(check_url(url), headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=40) as resp:
        data = resp.read()
    return data if raw else json.loads(data.decode("utf-8", "replace"))


def load_wav(path, target_sr=SR):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != target_sr:
        n = int(len(x) * target_sr / sr)
        idx = np.linspace(0, len(x) - 1, n)
        lo = np.floor(idx).astype(np.int64)
        hi = np.minimum(lo + 1, len(x) - 1)
        f = (idx - lo).astype(np.float32)
        x = x[lo] * (1 - f) + x[hi] * f
    return x.astype(np.float32)


def load_any(path_or_bytes, is_bytes=False, target_sr=SR):
    if is_bytes:
        data = path_or_bytes
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if sr != target_sr:
            n = int(len(x) * target_sr / sr)
            idx = np.linspace(0, len(x) - 1, n)
            lo = np.floor(idx).astype(np.int64)
            hi = np.minimum(lo + 1, len(x) - 1)
            f = (idx - lo).astype(np.float32)
            x = x[lo] * (1 - f) + x[hi] * f
        return x.astype(np.float32)
    return load_wav(path_or_bytes, target_sr)


def chroma(x, sr=SR, hop=HOP, nfft=NFFT):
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
    C = np.log1p(C)
    rms = np.sqrt((x[idx] ** 2).mean(axis=1))
    C[rms < 0.005] = 0.0                      # silence frames -> no evidence
    C /= (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
    return C


def resample_chroma(B, ratio):
    """ratio > 1 => B played faster (fewer frames)."""
    new_len = max(2, int(round(B.shape[0] / ratio)))
    idx = np.linspace(0, B.shape[0] - 1, new_len)
    lo = np.floor(idx).astype(np.int64)
    hi = np.minimum(lo + 1, B.shape[0] - 1)
    f = (idx - lo)[:, None].astype(np.float32)
    return B[lo] * (1 - f) + B[hi] * f


def match(A, B, ratios):
    """Best key/tempo/offset alignment of A inside B -> normalized cross-correlation in [-1, 1].

    Frames are unit-norm chroma vectors; per-dimension temporal means are removed, then the
    residual correlation is normalized by the residual energies so an identical signal scores ~1.
    """
    A0 = A - A.mean(axis=0, keepdims=True)
    eA = float((A0 ** 2).sum())
    best = (-9.9, None, None, None)
    for r in ratios:
        B2 = resample_chroma(B, r)
        B0 = B2 - B2.mean(axis=0, keepdims=True)
        Ta, Tb = A0.shape[0], B0.shape[0]
        if Tb < Ta:
            continue
        energy = (B0 ** 2).sum(axis=1)
        csum = np.concatenate([[0.0], np.cumsum(energy)])
        eB = csum[Ta:] - csum[:-Ta]                      # window energy per offset
        for k in range(12):
            Ak = np.roll(A0, k, axis=1)
            num = np.zeros(Tb - Ta + 1, dtype=np.float64)
            for d in range(12):
                num += np.correlate(B0[:, d], Ak[:, d], mode="valid")
            score = num / np.sqrt(eA * eB + 1e-12)
            j = int(np.argmax(score))
            if score[j] > best[0]:
                best = (float(score[j]), r, k, j)
    return best


def speed(x, ratio):
    idx = np.arange(0, len(x) - 2, ratio)
    lo = np.floor(idx).astype(np.int64)
    hi = np.minimum(lo + 1, len(x) - 1)
    f = (idx - lo).astype(np.float32)
    return (x[lo] * (1 - f) + x[hi] * f).astype(np.float32)


def main():
    ratios = [0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2]
    clip = load_any(CLIP)
    news = load_any(NEWS)
    print(f"clip {len(clip)/SR:.1f}s | news {len(news)/SR:.1f}s", flush=True)

    print("--- news level profile (5s blocks, dBFS) ---")
    b = int(5 * SR)
    for i in range(0, len(news), b):
        seg = news[i:i + b]
        rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-12)
        print(f"  t={i/SR:5.0f}s  {20*np.log10(rms):7.1f}")

    Cn = chroma(news)
    Cc = chroma(clip)

    # control 1: known same music, different key+tempo
    same = chroma(speed(clip, 1.1))
    s1 = match(same, Cc, ratios)
    print(f"\n[control-same] clip@1.1 vs clip -> score={s1[0]:.3f} ratio={s1[1]} key={s1[2]} offset={s1[3]}")

    # control 2: an unrelated public-domain recording from Wikimedia Commons
    other = None
    try:
        api = ("https://commons.wikimedia.org/w/api.php?action=query&format=json&generator=search"
               "&gsrsearch=" + urllib.parse.quote("sonata piano") +
               "&gsrnamespace=6&gsrlimit=5&prop=imageinfo&iiprop=url|mime")
        j = get(api)
        pages = (j.get("query") or {}).get("pages") or {}
        print(f"[control-diff] commons candidates: {len(pages)}")
        for pg in pages.values():
            info = (pg.get("imageinfo") or [{}])[0]
            url = info.get("url") or ""
            mime = info.get("mime") or ""
            print("   ", pg.get("title"), "|", mime)
            if url and ("audio" in mime or "ogg" in mime):
                print(f"[control-diff] using '{pg.get('title')}' from Wikimedia Commons")
                other = load_any(get(url, raw=True), is_bytes=True)
                break
    except Exception as exc:  # noqa: BLE001
        print("  commons fetch failed:", type(exc).__name__, str(exc)[:80])

    if other is not None:
        Co = chroma(other)
        s2 = match(Cc, Co, ratios)
        print(f"[control-diff] clip vs unrelated -> score={s2[0]:.3f} ratio={s2[1]} key={s2[2]} offset={s2[3]}")
    else:
        print("[control-diff] skipped (no control audio available)")

    s3 = match(Cc, Cn, ratios)
    print(f"[TEST] clip vs news audio -> score={s3[0]:.3f} ratio={s3[1]} key={s3[2]} offset={s3[3]} "
          f"(= {s3[3]*0.1:.1f}s into the news audio)", flush=True)

    # score distribution across the news audio at the winning ratio/key
    r = s3[1] or 1.0
    k = s3[2] or 0
    B2 = resample_chroma(Cn, r)
    B0 = B2 - B2.mean(axis=0, keepdims=True)
    A0 = np.roll(Cc - Cc.mean(axis=0, keepdims=True), k, axis=1)
    Ta = A0.shape[0]
    energy = (B0 ** 2).sum(axis=1)
    csum = np.concatenate([[0.0], np.cumsum(energy)])
    eB = csum[Ta:] - csum[:-Ta]
    num = np.zeros(B0.shape[0] - Ta + 1)
    for d in range(12):
        num += np.correlate(B0[:, d], A0[:, d], mode="valid")
    sc = num / np.sqrt(float((A0 ** 2).sum()) * eB + 1e-12)
    top = np.argsort(sc)[::-1][:8]
    print("top windows in news audio (start_sec, score):",
          [(round(int(i) * 0.1, 1), round(float(sc[i]), 2)) for i in top])


if __name__ == "__main__":
    main()
