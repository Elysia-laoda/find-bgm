import os
# -*- coding: utf-8 -*-
"""Download the DASH audio of a bilibili video and decode it to a mono WAV for analysis.

Only http/https on bilibili hosts and their CDN suffixes; private/loopback/reserved
addresses are rejected after DNS resolution. Writes one WAV into find-bgm\ for later analysis.
"""
import io
import ipaddress
import json
import socket
import sys
import urllib.parse
import urllib.request

import av
import numpy as np
import soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BVID = "BV17A4aejEyn"
CID = 25811554106
OUT = HERE + '/news_audio.wav'
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120"
ALLOWED_HOSTS = {"api.bilibili.com", "www.bilibili.com", "bilibili.com"}
CDN_SUFFIXES = (".bilivideo.com", ".bilivideo.cn", ".akamaized.net", ".szbdyd.com",
                ".mcdn.bilivideo.cn", ".bilibili.com")


def check_url(url):
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https"):
        raise ValueError("scheme not allowed: " + p.scheme)
    host = (p.hostname or "").lower()
    if not host or host == "localhost":
        raise ValueError("empty/loopback host rejected")
    if host not in ALLOWED_HOSTS and not any(host.endswith(s) for s in CDN_SUFFIXES):
        raise ValueError("host not allowed: " + host)
    for ip_text in {host} | {ai[4][0] for ai in socket.getaddrinfo(host, None)}:
        try:
            ip = ipaddress.ip_address(ip_text)
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_link_local:
            raise ValueError("private/reserved address rejected: " + ip_text)
    return url


def get(url, raw=False):
    check_url(url)
    req = urllib.request.Request(url, headers={
        "User-Agent": UA,
        "Referer": "https://www.bilibili.com/video/" + BVID,
        "Accept": "*/*",
    })
    with urllib.request.urlopen(req, timeout=40) as resp:
        data = resp.read()
    return data if raw else json.loads(data.decode("utf-8", "replace"))


def main():
    j = get(f"https://api.bilibili.com/x/player/playurl?bvid={BVID}&cid={CID}&fnval=16&fourk=1")
    d = j.get("data") or {}
    audios = ((d.get("dash") or {}).get("audio")) or []
    print("playurl code", j.get("code"), "| dash audio streams:", len(audios), flush=True)
    if not audios:
        print("no dash audio; data keys:", list(d.keys()))
        return
    a = sorted(audios, key=lambda x: -(x.get("bandwidth") or 0))[0]
    print("picked audio id", a.get("id"), "bw", a.get("bandwidth"), "codec", a.get("codecs"))
    data = get(a.get("baseUrl") or a.get("base_url"), raw=True)
    print("downloaded", len(data), "bytes")
    container = av.open(io.BytesIO(data))
    stream = container.streams.audio[0]
    chunks = [f.to_ndarray() for f in container.decode(stream)]
    audio = np.concatenate(chunks, axis=1)
    print("decoded", audio.shape, "sr", stream.sample_rate, "fmt", stream.format.name)
    mono = audio.mean(axis=0).astype("float32")
    sr = int(stream.sample_rate)
    sf.write(OUT, mono, sr)
    print("wrote", OUT, round(len(mono) / sr, 2), "s")


main()
