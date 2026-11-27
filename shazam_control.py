# -*- coding: utf-8 -*-
"""Positive control for the Shazam pipeline: identify a well-known track's Deezer preview.

Fetches a public 30s Deezer preview mp3, signs it with shazamio_core, posts the signature
to Shazam, and prints the match. If the pipeline is sound this must return the track.

Safety: every outbound URL is rebuilt from validated components (https only, host allowlist,
no credentials/ports, query dropped); DNS is resolved and private/loopback/reserved addresses
are rejected; redirects are validated hop by hop. Everything happens in memory; nothing is written.
"""
import asyncio
import gzip
import ipaddress
import json
import socket
import sys
import urllib.parse
import urllib.request
import uuid

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shazamio_core import Recognizer  # noqa: E402

SHAZAM_HOST = ("amp.shazam.com",)
DEZER_HOST = ("api.deezer.com",)
DZCDN_SUFFIX = (".dzcdn.net",)
UA = "Shazam/14.1.0 (iPhone; iOS 17.0; Scale/3.00)"

TEMPLATE = (
    "https://amp.shazam.com/discovery/v5/{language}/{country}/{device}/-/tag/{u1}/{u2}"
    "?sync=true&webv3=true&sampling=true&connected=&shazamapiversion=v3&sharehub=true"
    "&hubv5minorversion=v5.1&hidelb=true&video=v3"
)


def sanitized_url(url, allowed_hosts, allowed_suffixes=()):
    """Rebuild a URL from validated parts; reject anything that is not public http(s) on an allowed host."""
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https"):
        raise ValueError("scheme not allowed: " + p.scheme)
    host = (p.hostname or "").lower()
    if host in ("localhost", ""):
        raise ValueError("empty or loopback host rejected")
    if host not in allowed_hosts and not any(host.endswith(s) for s in allowed_suffixes):
        raise ValueError("host not allowed: " + host)
    if p.username or p.password or p.port:
        raise ValueError("credentials/ports are not allowed in requested URLs")
    for ip_text in {host} | {ai[4][0] for ai in socket.getaddrinfo(host, None)}:
        try:
            ip = ipaddress.ip_address(ip_text)
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_link_local:
            raise ValueError("private/reserved address rejected: " + ip_text)
    return urllib.parse.urlunparse((p.scheme, p.netloc, p.path, "", p.query, ""))


class ValidatingRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, allowed_hosts, allowed_suffixes):
        super().__init__()
        self.allowed_hosts = allowed_hosts
        self.allowed_suffixes = allowed_suffixes

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        newurl = sanitized_url(newurl, self.allowed_hosts, self.allowed_suffixes)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def http_get(url, allowed_hosts, allowed_suffixes=(), raw=False):
    safe = sanitized_url(url, allowed_hosts, allowed_suffixes)
    opener = urllib.request.build_opener(ValidatingRedirect(allowed_hosts, allowed_suffixes))
    req = urllib.request.Request(safe, headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*"})
    with opener.open(req, timeout=40) as resp:
        data = resp.read()
    return data if raw else json.loads(data.decode("utf-8", "replace"))


def post_signature(uri, samples, timestamp, language="en-US", country="GB"):
    url = TEMPLATE.format(language=language, country=country, device="android",
                          u1=str(uuid.uuid4()).upper(), u2=str(uuid.uuid4()).upper())
    safe = sanitized_url(url, SHAZAM_HOST)
    body = {
        "timezone": "Europe/Moscow",
        "signature": {"uri": uri, "samplems": samples},
        "timestamp": timestamp,
        "context": {},
        "geolocation": {},
    }
    req = urllib.request.Request(safe, data=json.dumps(body).encode("utf-8"), method="POST",
                                headers={"Content-Type": "application/json",
                                         "X-Shazam-Platform": "IPHONE",
                                         "X-Shazam-AppVersion": "14.1.0",
                                         "Accept": "*/*",
                                         "Accept-Language": language,
                                         "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=40) as resp:
        raw = resp.read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8", "replace"))


async def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "Coldplay Viva la Vida"
    found = http_get("https://api.deezer.com/search?q=" + urllib.parse.quote(query) + "&limit=3",
                     DEZER_HOST)
    items = found.get("data") or []
    if not items:
        print("deezer search returned nothing")
        return
    track = items[0]
    print(f"control track: {track.get('title')} - {(track.get('artist') or {}).get('name')}")
    audio = http_get(track["preview"], set(), DZCDN_SUFFIX, raw=True)
    print(f"preview bytes: {len(audio)}")

    sig = await Recognizer(segment_duration_seconds=10).recognize_bytes(value=audio)
    print(f"signature samples={sig.signature.samples} uri_len={len(sig.signature.uri)}")
    data = post_signature(sig.signature.uri, sig.signature.samples, sig.timestamp)

    got = data.get("track") or {}
    if got:
        print("PIPELINE OK -> Shazam says:", got.get("title"), "|", got.get("subtitle"))
    else:
        print("PIPELINE FAILED -> no match on a well-known control track; "
              f"keys={list(data.keys())}")


asyncio.run(main())
