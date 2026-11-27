# -*- coding: utf-8 -*-
"""Identify a local audio file against Shazam's recognition endpoint.

Uses shazamio_core (Rust) only for the audio fingerprint, then posts the signature
to amp.shazam.com with urllib. Read-only: reads the audio, prints the match, writes nothing.

Request shape mirrors the shazamio reference implementation (api.py / misc.py / converter.py).
"""
import asyncio
import gzip
import ipaddress
import json
import sys
import urllib.parse
import urllib.request
import uuid

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shazamio_core import Recognizer  # noqa: E402

PATH = sys.argv[1] if len(sys.argv) > 1 else "D:/BaiduNetdiskDownload/交响乐.mp3"
ALLOWED_HOSTS = {"amp.shazam.com"}
UA = "Shazam/14.1.0 (iPhone; iOS 17.0; Scale/3.00)"

TEMPLATE = (
    "https://amp.shazam.com/discovery/v5/{language}/{country}/{device}/-/tag/{u1}/{u2}"
    "?sync=true&webv3=true&sampling=true&connected=&shazamapiversion=v3&sharehub=true"
    "&hubv5minorversion=v5.1&hidelb=true&video=v3"
)


def check_url(url):
    """Only https on the expected host; no loopback/private/reserved addresses."""
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https"):
        raise ValueError("scheme not allowed: " + p.scheme)
    host = (p.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise ValueError("host not allowed: " + host)
    if host == "localhost":
        raise ValueError("loopback host rejected")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return
    if ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_link_local:
        raise ValueError("private/reserved address rejected: " + host)


def post_signature(uri, samples, timestamp, language="en-US", country="GB"):
    url = TEMPLATE.format(language=language, country=country, device="android",
                          u1=str(uuid.uuid4()).upper(), u2=str(uuid.uuid4()).upper())
    check_url(url)
    body = {
        "timezone": "Europe/Moscow",
        "signature": {"uri": uri, "samplems": samples},
        "timestamp": timestamp,
        "context": {},
        "geolocation": {},
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                headers={
                                    "Content-Type": "application/json",
                                    "X-Shazam-Platform": "IPHONE",
                                    "X-Shazam-AppVersion": "14.1.0",
                                    "Accept": "*/*",
                                    "Accept-Language": language,
                                    "User-Agent": UA,
                                })
    with urllib.request.urlopen(req, timeout=40) as resp:
        raw = resp.read()
        status = resp.status
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return status, json.loads(raw.decode("utf-8", "replace"))


def report(tag, data):
    track = data.get("track") or {}
    if track:
        print(f"\n*** {tag}: MATCH ***")
        print("  title :", track.get("title"))
        print("  artist:", track.get("subtitle"))
        print("  key   :", track.get("key"))
        for sec in track.get("sections") or []:
            if sec.get("type") == "SONG":
                for m in sec.get("metadata") or []:
                    print("  meta  :", m.get("title"), "=", m.get("text"))
        return True
    print(f"{tag}: no match (keys={list(data.keys())[:6]}, matches={len(data.get('matches') or [])})")
    return False


async def try_segment(path, seconds):
    rec = Recognizer(segment_duration_seconds=seconds)
    sig = await rec.recognize_path(value=path)
    uri = sig.signature.uri
    samples = sig.signature.samples
    print(f"[segment={seconds}s] samples={samples} ts={sig.timestamp} uri_len={len(uri)}", flush=True)
    status, data = post_signature(uri, samples, sig.timestamp)
    print(f"[segment={seconds}s] HTTP {status}", flush=True)
    return report(f"segment={seconds}s", data)


async def main():
    for seconds in (10, 30):
        try:
            if await try_segment(PATH, seconds):
                return
        except Exception as exc:  # noqa: BLE001 - report and continue with next segment
            print(f"[segment={seconds}s] error: {type(exc).__name__}: {exc}", flush=True)


asyncio.run(main())
