# -*- coding: utf-8 -*-
r"""Drive a debug Chrome over CDP so bilibili sees the browser's own login state.

WHY THIS EXISTS
    bilibili only serves the full comment list to a logged-in client (all_count can be 2446 while
    a logged-out API call returns 9). This script never reads, prints or stores cookies: Chrome
    attaches them itself, and we only read the JSON body the page renders.

SETUP (once)
    python bili_browser.py login
    -> opens Chrome with a dedicated profile (%LOCALAPPDATA%\dsh-bili-profile) on bilibili.com.
       Log in there. The profile persists, so later runs are already logged in.
    Chrome refuses --remote-debugging-port on the DEFAULT profile since v136, hence the
    dedicated one.

PULL
    python bili_browser.py pull --oid <aid> [--mode 2|3] [--pages 5] [--sleep 3]

RATE LIMIT -- the hard rule
    Never lower --sleep below 3 s and never raise --pages in a burst: bilibili's risk control is
    IP level and can lock the address out for HOURS. On HTTP/code 412 the script stops and does
    not retry (retrying restarts the cooldown clock). Do not run two pulls at once.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request

import websocket                      # websocket-client

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bili_pull as bp                # noqa: E402  (signing, comment collection, reporting)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PORT = 9222
PROFILE = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "dsh-bili-profile")
CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    os.path.join(os.environ.get("LOCALAPPDATA", ""), r"Google\Chrome\Application\chrome.exe"),
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
SAFE_FLOOR = 3.0
DEBUG_URL = f"http://127.0.0.1:{PORT}"


def chrome_path():
    for p in CHROME_CANDIDATES:
        if p and os.path.exists(p):
            return p
    raise SystemExit("no Chrome/Edge found; edit CHROME_CANDIDATES in this file")


def targets():
    with urllib.request.urlopen(DEBUG_URL + "/json", timeout=5) as r:
        return json.load(r)


def ensure_chrome(url="https://www.bilibili.com/"):
    """Start the debug browser if the debugging port is not already answering."""
    try:
        targets()
        return False
    except Exception:  # noqa: BLE001
        pass
    # --remote-allow-origins: Chrome 403s a DevTools websocket that carries an Origin header.
    args = [chrome_path(), f"--remote-debugging-port={PORT}", f"--user-data-dir={PROFILE}",
            "--remote-allow-origins=*", "--no-first-run", "--no-default-browser-check",
            "--new-window", url]
    subprocess.Popen(args, close_fds=True)
    for _ in range(60):
        time.sleep(0.5)
        try:
            targets()
            return True
        except Exception:  # noqa: BLE001
            continue
    raise SystemExit("Chrome did not open the debugging port; is another Chrome already holding it?")


class Tab:
    """Minimal CDP client. Deliberately does NOT expose Network.getCookies/Storage.getCookies."""

    def __init__(self, ws_url):
        self.ws = websocket.create_connection(ws_url, timeout=30, suppress_origin=True)
        self._id = 0

    def send(self, method, **params):
        self._id += 1
        self.ws.send(json.dumps({"id": self._id, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self._id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def evaluate(self, expression):
        r = self.send("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        return (r.get("result") or {}).get("value")

    def close(self):
        try:
            self.ws.close()
        except Exception:  # noqa: BLE001
            pass


def new_tab(url):
    """Open a tab (Chrome requires PUT for /json/new) and return its CDP websocket URL."""
    req = urllib.request.Request(f"{DEBUG_URL}/json/new?{urllib.parse.quote(url, safe='')}", method="PUT")
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)["webSocketDebuggerUrl"]


def close_tab(ws_url):
    tid = ws_url.rsplit("/", 1)[-1]
    try:
        req = urllib.request.Request(f"{DEBUG_URL}/json/close/{tid}", method="PUT")
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:  # noqa: BLE001
        pass


def wait_text(tab, timeout=25.0):
    """Poll the rendered body until the JSON document has arrived."""
    end = time.time() + timeout
    last = ""
    while time.time() < end:
        try:
            txt = tab.evaluate("document.body ? document.body.innerText : ''") or ""
        except Exception:  # noqa: BLE001
            txt = ""
        if txt.strip():
            last = txt
            if txt.lstrip().startswith("{") or txt.lstrip().startswith("["):
                try:
                    json.loads(txt)
                    return txt
                except Exception:  # noqa: BLE001
                    pass
        time.sleep(0.4)
    return last


def cmd_login(ns):
    started = ensure_chrome("https://www.bilibili.com/")
    print("chrome started" if started else "chrome already running on the debug port")
    print(f"profile: {PROFILE}")
    print("Log in to bilibili in that window (QR scan). The profile persists; later pulls reuse it.")
    print("Verify with:  python bili_browser.py whoami")


def cmd_whoami(_ns):
    ensure_chrome()
    t = targets()
    page = next((x for x in t if x.get("type") == "page"), t[0])
    tab = Tab(page["webSocketDebuggerUrl"])
    tab.send("Page.navigate", url="https://api.bilibili.com/x/web-interface/nav")
    txt = wait_text(tab)
    tab.close()
    try:
        j = json.loads(txt)
    except Exception:  # noqa: BLE001
        print("could not read nav:", txt[:200])
        return
    d = j.get("data") or {}
    print(f"code={j.get('code')} isLogin={d.get('isLogin')} uname={d.get('uname')!r} "
          f"vip={((d.get('vipStatus') or 0))}")
    if not d.get("isLogin"):
        print("-> not logged in. Run: python bili_browser.py login")


def cmd_pull(ns):
    if ns.sleep < SAFE_FLOOR:
        print(f"[guard] --sleep {ns.sleep} raised to {SAFE_FLOOR}s: bursts get the IP throttled for HOURS.",
              file=sys.stderr)
        ns.sleep = SAFE_FLOOR
    ensure_chrome()
    mixin = bp.wbi()                      # anonymous read of the rotating wbi keys
    os.makedirs(ns.out, exist_ok=True)
    seen, pages, token = {}, [], ""
    ws_url = new_tab("about:blank")
    tab = Tab(ws_url)
    try:
        for i in range(ns.pages):
            params = {"oid": str(ns.oid), "type": "1", "mode": str(ns.mode),
                      "pagination_str": bp.pagination_str(token), "plat": "1",
                      "web_location": "1315875"}
            url = bp.signed(bp.MAIN, params, mixin)
            tab.send("Page.navigate", url=url)
            txt = wait_text(tab)
            with open(os.path.join(ns.out, f"page{i + 1:03d}.json"), "w", encoding="utf-8") as fh:
                fh.write(txt)
            try:
                j = json.loads(txt)
            except Exception:  # noqa: BLE001
                print(f"  page {i + 1}: not JSON (login wall or WAF). first 200 chars: {txt[:200]}")
                break
            if j.get("code") != 0:
                print(f"  page {i + 1}: STOP code={j.get('code')} msg={j.get('message')}")
                print("  -> if this is -412, stop for 10-15+ minutes; retrying restarts the clock.")
                break
            data = j.get("data") or {}
            bp.collect(data, seen, pages)
            cur = data.get("cursor") or {}
            nxt = (cur.get("pagination_reply") or {}).get("next_offset")
            print(f"  page {i + 1}: all_count={cur.get('all_count')} is_end={cur.get('is_end')} "
                  f"collected={len(seen)}")
            if not (data.get("replies") or []) or cur.get("is_end") or not nxt or nxt == token:
                break
            token = nxt
            time.sleep(ns.sleep)
    finally:
        tab.close()
        close_tab(ws_url)
    print("raw pages saved to", ns.out)
    bp.report(seen, [k for k in (ns.kw or "").split(",") if k] or bp.DEFAULT_KW, top_n=ns.top)


def cmd_nested(ns):
    """Fetch the nested replies (楼中楼) that a top-level page only ships as a 2-3 item preview."""
    if ns.sleep < SAFE_FLOOR:
        print(f"[guard] --sleep {ns.sleep} raised to {SAFE_FLOOR}s.", file=sys.stderr)
        ns.sleep = SAFE_FLOOR
    ensure_chrome()
    roots = {}
    for name in sorted(os.listdir(ns.src)):
        if not name.lower().endswith(".json"):
            continue
        try:
            with open(os.path.join(ns.src, name), encoding="utf-8") as fh:
                j = json.load(fh)
        except Exception:  # noqa: BLE001
            continue
        for r in ((j.get("data") or {}).get("replies") or []):
            if isinstance(r, dict) and r.get("rpid"):
                roots[r["rpid"]] = {"rcount": r.get("rcount") or 0,
                                    "embedded": len(r.get("replies") or []),
                                    "like": r.get("like", 0)}
    todo = {k: v for k, v in roots.items() if v["rcount"] > v["embedded"]}
    print(f"{len(roots)} roots seen; {len(todo)} need extra nested fetches "
          f"({sum(v['rcount'] - v['embedded'] for v in todo.values())} replies)", flush=True)
    os.makedirs(ns.out, exist_ok=True)
    ws_url = new_tab("about:blank")
    tab = Tab(ws_url)
    fetched = 0
    try:
        for i, (rpid, info) in enumerate(todo.items(), 1):
            target, got, pn = info["rcount"] - info["embedded"], 0, 1
            while got < target and pn <= 10:
                url = (f"https://api.bilibili.com/x/v2/reply/reply?oid={ns.oid}&type=1"
                       f"&root={rpid}&ps=20&pn={pn}&web_location=333.788")
                tab.send("Page.navigate", url=url)
                txt = wait_text(tab)
                with open(os.path.join(ns.out, f"root{rpid}_p{pn}.json"), "w", encoding="utf-8") as fh:
                    fh.write(txt)
                try:
                    j = json.loads(txt)
                except Exception:  # noqa: BLE001
                    print(f"  [{i}/{len(todo)}] root {rpid} p{pn}: not JSON: {txt[:120]}")
                    break
                if j.get("code") != 0:
                    print(f"  [{i}/{len(todo)}] root {rpid} p{pn}: code={j.get('code')} {j.get('message')}")
                    if j.get("code") in (-412, -352):
                        raise SystemExit("risk control hit; stop and wait, do not retry")
                    break
                data = j.get("data") or {}
                reps = data.get("replies") or []
                got += len(reps)
                print(f"  [{i}/{len(todo)}] root {rpid} p{pn}: +{len(reps)} ({got}/{target}) "
                      f"total={((data.get('page') or {}).get('count'))}", flush=True)
                if len(reps) < 20:
                    break
                pn += 1
                time.sleep(ns.sleep)
            fetched += got
            time.sleep(ns.sleep)
    finally:
        tab.close()
        close_tab(ws_url)
    print(f"nested replies fetched: {fetched}; raw saved to {ns.out}")


def main():
    ap = argparse.ArgumentParser(description="bilibili comments through a debug Chrome (CDP)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("login")
    sub.add_parser("whoami")
    p = sub.add_parser("pull")
    p.add_argument("--oid", required=True, help="aid of the video (see bili_pull.py view BV...)")
    p.add_argument("--mode", type=int, default=2, help="2 = time order (needs login for full list)")
    p.add_argument("--pages", type=int, default=3)
    p.add_argument("--sleep", type=float, default=3.0)
    p.add_argument("--out", default="_bili_pages")
    p.add_argument("--kw", default="")
    p.add_argument("--top", type=int, default=30)
    n = sub.add_parser("nested", help="fetch 楼中楼 that the top-level pages only preview")
    n.add_argument("--oid", required=True)
    n.add_argument("--from", dest="src", required=True, help="directory of top-level pages")
    n.add_argument("--out", required=True)
    n.add_argument("--sleep", type=float, default=3.0)
    ns = ap.parse_args()
    {"login": cmd_login, "whoami": cmd_whoami, "pull": cmd_pull, "nested": cmd_nested}[ns.cmd](ns)


if __name__ == "__main__":
    main()
