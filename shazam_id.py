# -*- coding: utf-8 -*-
"""Identify a local audio file via Shazam's public recognition endpoint (shazamio).

Only reads the given file and talks to Shazam; writes nothing.
"""
import asyncio
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from shazamio import Shazam  # noqa: E402


async def main(path):
    shazam = Shazam()
    result = await shazam.recognize(path)
    track = (result or {}).get("track") or {}
    if track:
        print("MATCH")
        print("  title :", track.get("title"))
        print("  artist:", track.get("subtitle"))
        print("  key   :", track.get("key"))
        sections = track.get("sections") or []
        for sec in sections:
            if sec.get("type") == "SONG":
                for m in sec.get("metadata") or []:
                    print("  meta  :", m.get("title"), "=", m.get("text"))
    else:
        print("NO MATCH")
    print("--- raw (trimmed) ---")
    raw = json.dumps(result, ensure_ascii=False)
    print(raw[:2000])


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "D:/BaiduNetdiskDownload/交响乐.mp3"))
