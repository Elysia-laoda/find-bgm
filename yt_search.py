# -*- coding: utf-8 -*-
"""Search YouTube for the hidden music of the Last Supper and list candidates (metadata only)."""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from yt_dlp import YoutubeDL  # noqa: E402

QUERIES = [
    "La Musica Celata Pala Leonardo",
    "Leonardo da Vinci hidden music Last Supper Pala",
    "musica celata Ultima Cena Leonardo Pala",
    "hidden music last supper da vinci organ",
    "Pala last supper hidden music interview",
]

OPTS = {
    "quiet": True,
    "no_warnings": True,
    "skip_download": True,
    "extract_flat": "in_playlist",
    "noplaylist": True,
    "socket_timeout": 20,
}


def main():
    with YoutubeDL(OPTS) as ydl:
        for q in QUERIES:
            print("### " + q, flush=True)
            try:
                info = ydl.extract_info("ytsearch8:" + q, download=False)
                for e in (info.get("entries") or []):
                    dur = e.get("duration")
                    print(f"  {e.get('title')} | {dur}s | {e.get('uploader')} | "
                          f"https://youtu.be/{e.get('id')}")
            except Exception as exc:  # noqa: BLE001
                print("  ERR", type(exc).__name__, str(exc)[:160])


main()
