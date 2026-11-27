# -*- coding: utf-8 -*-
"""Second-pass identification: try sliding 10s windows and speed variants of the clip.

Why: Shazam signs only the first N seconds by default, so a clip whose music starts later
(or that was sped up / slowed down to dodge copyright matching) can come back as no-match.

Safety: every outbound URL is rebuilt from validated parts (https only, host allowlist,
private/loopback/reserved addresses rejected after DNS resolution). All in memory.
"""
import asyncio
import gzip
import io
import ipaddress
import json
import math
import socket
import sys
import urllib.parse
import urllib.request
import uuid

import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shazamio_core import Recognizer  # noqa: E402

PATH = sys.argv[1] if len(sys.argv) > 1 else "D:/BaiduNetdiskDownload/交响乐.mp3"
SHAZAM_HOST = ("amp.shazam.com",)
UA = "Shazam/14.1.0 (iPhone; iOS 17.0; Scale/3.00)"
TEMPLATE = (
    "https://amp.shazam.com/discovery/v5/{language}/{country}/{device}/-/tag/{u1}/{u2}"
    "?sync=true&webv3=true&sampling=true&connected=&shazamapiversion=v3&sharehub=true"
    "&hubv5minorversion=v5.1&hidelb=true&video=v3"
)


def sanitized_url(url, allowed_hosts):
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https"):
        raise ValueError("scheme not allowed: " + p.scheme)
    host = (p.hostname or "").lower()
    if host not in allowed_hosts:
        raise ValueError("host not allowed: " + host)
    if p.username or p.password or p.port:
        raise ValueError("credentials/ports not allowed")
    for ip_text in {host} | {ai[4][0] for ai in socket.getaddrinfo(host, None)}:
        try:
            ip = ipaddress.ip_address(ip_text)
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_link_local:
            raise ValueError("private/reserved address rejected: " + ip_text)
    return urllib.parse.urlunparse((p.scheme, p.netloc, p.path, "", p.query, ""))


def post_signature(uri, samples, timestamp, language="en-US", country="GB"):
    url = TEMPLATE.format(language=language, country=country, device="android",
                          u1=str(uuid.uuid4()).upper(), u2=str(uuid.uuid4()).upper())
    safe = sanitized_url(url, SHAZAM_HOST)
    body = {"timezone": "Europe/Moscow",
            "signature": {"uri": uri, "samplems": samples},
            "timestamp": timestamp, "context": {}, "geolocation": {}}
    req = urllib.request.Request(safe, data=json.dumps(body).encode("utf-8"), method="POST",
                                headers={"Content-Type": "application/json",
                                         "X-Shazam-Platform": "IPHONE",
                                         "X-Shazam-AppVersion": "14.1.0",
                                         "Accept": "*/*", "Accept-Language": language,
                                         "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=40) as resp:
        raw = resp.read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8", "replace"))


def wav_bytes(audio, sr):
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


async def query(tag, audio, sr):
    sig = await Recognizer(segment_duration_seconds=10).recognize_bytes(value=wav_bytes(audio, sr))
    data = post_signature(sig.signature.uri, sig.signature.samples, sig.timestamp)
    track = data.get("track") or {}
    if track:
        print(f"\n*** MATCH [{tag}] ***")
        print("  title :", track.get("title"))
        print("  artist:", track.get("subtitle"))
        print("  key   :", track.get("key"))
        for sec in track.get("sections") or []:
            if sec.get("type") == "SONG":
                for m in sec.get("metadata") or []:
                    print("  meta  :", m.get("title"), "=", m.get("text"))
        return True
    print(f"[{tag}] no match", flush=True)
    return False


def main():
    audio, sr = sf.read(io.BytesIO(open(PATH, "rb").read()), dtype="float32")
    if audio.ndim > 1:
        mono = audio.mean(axis=1)
    else:
        mono = audio
    total = len(mono) / sr
    print(f"duration {total:.2f}s @ {sr}Hz")

    print("--- level profile (2s blocks) ---")
    block = int(2 * sr)
    for i in range(0, len(mono), block):
        seg = mono[i:i + block]
        rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-12)
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        freqs = np.fft.rfftfreq(len(seg), 1 / sr)
        centroid = float((spec * freqs).sum() / (spec.sum() + 1e-12))
        print(f"  t={i/sr:5.1f}s  rms={20*math.log10(rms):7.1f} dBFS  centroid={centroid:7.0f} Hz")

    print("\n--- sliding 10s windows ---")
    for start in (0, 5, 10, 15, 20):
        win = mono[int(start * sr):int((start + 10) * sr)]
        if len(win) < sr * 5:
            continue
        if asyncio.run(query(f"window {start}-{start+10}s", win, sr)):
            return

    print("\n--- speed variants (tape-style resample) ---")
    for ratio in (1.05, 1.1, 0.95, 0.9, 1.2, 0.85):
        idx = np.arange(0, len(mono) - 2, ratio)
        idx = idx[idx < len(mono) - 1]
        lo = idx.astype(np.int64)
        frac = (idx - lo).astype(np.float32)
        shifted = mono[lo] * (1 - frac) + mono[lo + 1] * frac
        if asyncio.run(query(f"speed x{ratio}", shifted[:int(sr * 10)], sr)):
            return
    print("\nno match on any window or speed variant")


main()
