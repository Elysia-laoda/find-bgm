# -*- coding: utf-8 -*-
"""Call the public ACE-Step v1.5 space in cover mode to re-render / extend the piece.

Self-heals: if gradio_client reports a missing required parameter, it is filled with None and
the call is retried. Uploads the user's clean 30 s excerpt; the space uses its own free GPU.
"""
import re
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from gradio_client import Client, handle_file  # noqa: E402

SRC = "D:/BaiduNetdiskDownload/交响乐.mp3"
PROMPT = ("solemn pipe organ requiem, very slow adagio, 3/4 time, modal E-flat minor with a "
          "flattened second, sustained drone bass, renaissance sacred music, church acoustics, "
          "instrumental, no drums, no vocals")
DURATION = float(sys.argv[1]) if len(sys.argv) > 1 else 45.0


def make_client():
    for i in range(4):
        try:
            return Client("ACE-Step/Ace-Step-v1.5", verbose=False)
        except Exception as exc:  # noqa: BLE001
            print("client failed:", type(exc).__name__, str(exc)[:80], flush=True)
            time.sleep(3 * (i + 1))
    raise SystemExit("could not reach the space")


def main():
    c = make_client()
    print("connected", flush=True)
    kwargs = {
        "selected_model": "acestep-v15-turbo",
        "generation_mode": "cover",
        "simple_query_input": "",
        "simple_vocal_language": "unknown",
        "param_4": PROMPT,          # Prompt
        "param_5": "",              # Lyrics
        "param_6": 57,              # BPM
        "param_7": "Eb minor",      # Key
        "param_8": "3",             # Time signature
        "param_15": DURATION,       # Audio Duration (seconds)
        "param_16": 1,              # batch size
        "param_17": handle_file(SRC),   # Source Audio
        "param_23": "cover",        # task selector
    }
    for _ in range(15):
        try:
            out = c.predict(**kwargs, api_name="/generation_wrapper")
            break
        except TypeError as exc:
            m = re.search(r"required argument: (\w+)", str(exc))
            if not m or m.group(1) in kwargs:
                print("unhandled TypeError:", str(exc)[:300])
                raise
            kwargs[m.group(1)] = None
            print("filling", m.group(1), "= None", flush=True)
    else:
        raise SystemExit("gave up filling required params")

    print("result type:", type(out).__name__)
    items = out if isinstance(out, (list, tuple)) else [out]
    for i, v in enumerate(items[:14]):
        print(f"  [{i}] {str(v)[:220]}")


main()
