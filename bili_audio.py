# -*- coding: utf-8 -*-
"""Download a bilibili video's DASH audio and decode it to a mono WAV (PyAV).

Usage
    python bili_audio.py BV1xxxxxxxxx [--page 1] [--out path.wav] [--sr 22050]

Picks the highest-bandwidth DASH audio stream, decodes in memory, writes mono float WAV.
Outbound traffic is restricted to bilibili hosts and their CDN suffixes; private/loopback/reserved
addresses are rejected after DNS resolution.
"""
import argparse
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

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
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
            raise ValueError("private/reserved rejected: " + ip_text)
    return url


def get(url, bvid, raw=False):
    check_url(url)
    req = urllib.request.Request(url, headers={
        "User-Agent": UA, "Referer": "https://www.bilibili.com/video/" + bvid, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    return data if raw else json.loads(data.decode("utf-8", "replace"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bvid")
    ap.add_argument("--page", type=int, default=1)
    ap.add_argument("--out", default="")
    ap.add_argument("--sr", type=int, default=0, help="resample target; 0 keeps the source rate")
    ns = ap.parse_args()

    v = get(f"https://api.bilibili.com/x/web-interface/view?bvid={ns.bvid}", ns.bvid)
    if v.get("code") != 0:
        raise SystemExit(f"view failed: code={v.get('code')} msg={v.get('message')}")
    d = v["data"]
    pages = d.get("pages") or []
    cid = d["cid"] if not pages else pages[ns.page - 1]["cid"]
    print(f"{ns.bvid} aid={d['aid']} cid={cid} page={ns.page}/{max(1, len(pages))}\n{d.get('title', '')}")

    j = get(f"https://api.bilibili.com/x/player/playurl?bvid={ns.bvid}&cid={cid}&fnval=16&fourk=1", ns.bvid)
    audios = ((j.get("data") or {}).get("dash") or {}).get("audio") or []
    print("playurl code", j.get("code"), "| dash audio streams:", len(audios), flush=True)
    if not audios:
        raise SystemExit("no DASH audio; try a different --page or check that the video is public")
    a = sorted(audios, key=lambda x: -(x.get("bandwidth") or 0))[0]
    print("picked audio id", a.get("id"), "bw", a.get("bandwidth"), "codec", a.get("codecs"))

    data = get(a.get("baseUrl") or a.get("base_url"), ns.bvid, raw=True)
    print("downloaded", len(data), "bytes")
    container = av.open(io.BytesIO(data))
    stream = container.streams.audio[0]
    chunks = [f.to_ndarray() for f in container.decode(stream)]
    audio = np.concatenate(chunks, axis=1)
    mono = audio.mean(axis=0).astype("float32")
    sr = int(stream.sample_rate)
    if ns.sr and ns.sr != sr:
        n = int(len(mono) * ns.sr / sr)
        idx = np.linspace(0, len(mono) - 1, n)
        lo = np.floor(idx).astype(np.int64)
        hi = np.minimum(lo + 1, len(mono) - 1)
        f = (idx - lo).astype(np.float32)
        mono = (mono[lo] * (1 - f) + mono[hi] * f).astype("float32")
        sr = ns.sr
    out = ns.out or (ns.bvid + "_audio.wav")
    sf.write(out, mono, sr)
    print("wrote", out, round(len(mono) / sr, 2), "s  sr", sr, "channels 1")


if __name__ == "__main__":
    main()
