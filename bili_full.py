# -*- coding: utf-8 -*-
r"""Full comment crawl for one video: every top-level comment AND every sub-reply (楼中楼).

Built for a long, rate-limited run:
  * state.json in --out remembers the top-level cursor and which roots are finished -> resumable
  * every raw response is written to disk before the next request goes out
  * --sleep has a 3 s floor; on code -412 it stops and tells you to wait (never retries)

Usage
  python bili_full.py crawl --oid <aid> --out <dir> [--sleep 3] [--max-requests N]
  python bili_full.py report --out <dir> [--kw "a,b"] [--top 40]

Needs the debug Chrome to be logged in (see bili_browser.py login / whoami). Cookies stay in
the browser: this script only reads the JSON body the page renders.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bili_browser as bb            # noqa: E402
import bili_pull as bp               # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SUB = "https://api.bilibili.com/x/v2/reply/reply"
SAFE_FLOOR = 3.0


class RiskControl(Exception):
    """Raised on code -412: stop, wait, never retry in a loop."""


def load_state(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            st = json.load(fh)
        print(f"[resume] {path}: requests={st.get('requests')} top_token={st.get('top_token')!r} "
              f"roots done={sum(1 for v in st.get('roots', {}).values() if v.get('done'))}"
              f"/{len(st.get('roots', {}))}")
        return st
    return {"requests": 0, "top_token": "", "top_done": False, "roots": {}, "started": time.time()}


def save_state(path, st):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(st, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def harvest(obj, out, seen):
    """Collect every reply object anywhere in a response body.

    Level comes from the reply itself (root == 0 means top-level), never from the key it was
    nested under: a sub-reply response also has a "replies" key, so key-based tagging mislabels
    every 楼中楼 as top-level (measured 2026-10-10: 190 "top-level" instead of 45+84).
    """
    if isinstance(obj, str):
        return
    if isinstance(obj, dict):
        if obj.get("rpid") and isinstance(obj.get("content"), dict):
            rp = str(obj["rpid"])
            if rp not in seen:
                is_top = str(obj.get("root") or "0") in ("0", "")
                seen[rp] = {
                    "rpid": rp,
                    "level": "top" if is_top else "sub",
                    "root": str(obj.get("root") or "0"),
                    "parent": str(obj.get("parent") or "0"),
                    "mid": str(obj.get("mid") or ""),
                    "uname": (obj.get("member") or {}).get("uname", "?"),
                    "msg": (obj["content"].get("message") or "").replace("\r", " ").strip(),
                    "like": obj.get("like") or 0,
                    "ctime": obj.get("ctime") or 0,
                    "rcount": obj.get("rcount") or 0,
                }
                out.append(seen[rp])          # append only when newly seen: no duplicates
        for val in obj.values():
            harvest(val, out, seen)
    elif isinstance(obj, list):
        for val in obj:
            harvest(val, out, seen)


class Crawler:
    def __init__(self, ns):
        self.ns = ns
        self.dir = ns.out
        os.makedirs(os.path.join(self.dir, "top"), exist_ok=True)
        os.makedirs(os.path.join(self.dir, "sub"), exist_ok=True)
        self.state_path = os.path.join(self.dir, "state.json")
        self.state = load_state(self.state_path)
        bb.ensure_chrome()
        self.mixin = bp.wbi()
        self.ws = bb.new_tab("about:blank")
        self.tab = bb.Tab(self.ws)

    def close(self):
        self.tab.close()
        bb.close_tab(self.ws)

    def budget_left(self):
        return self.ns.max_requests - self.state["requests"]

    def fetch(self, url, path):
        if self.budget_left() <= 0:
            raise StopIteration("request budget exhausted")
        self.tab.send("Page.navigate", url=url)
        txt = bb.wait_text(self.tab)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(txt)
        self.state["requests"] += 1
        save_state(self.state_path, self.state)
        try:
            j = json.loads(txt)
        except Exception:  # noqa: BLE001
            print(f"  [warn] non-JSON from {url[:90]} -> {txt[:120]!r}")
            j = None
        if isinstance(j, dict):
            if j.get("code") == -412:
                raise RiskControl("code -412")
            if j.get("code") not in (0, None):
                print(f"  [warn] code={j.get('code')} msg={j.get('message')} for {url[:90]}")
        print(f"  [{self.state['requests']:>4}/{self.ns.max_requests}] {path.split(os.sep)[-1]}", flush=True)
        time.sleep(self.ns.sleep)
        return j

    def crawl_top(self):
        aid = str(self.ns.oid)
        while not self.state["top_done"]:
            token = self.state["top_token"]
            page = len([f for f in os.listdir(os.path.join(self.dir, "top")) if f.endswith(".json")]) + 1
            url = bp.signed(bp.MAIN, {"oid": aid, "type": "1", "mode": str(self.ns.mode),
                                      "pagination_str": bp.pagination_str(token), "plat": "1",
                                      "web_location": "1315875"}, self.mixin)
            j = self.fetch(url, os.path.join(self.dir, "top", f"page{page:03d}.json"))
            if not j or j.get("code") != 0:
                print("  [top] stop: response was not code 0")
                return
            data = j.get("data") or {}
            cur = data.get("cursor") or {}
            reps = data.get("replies") or []
            for r in reps:
                rp = str(r.get("rpid"))
                if rp not in self.state["roots"]:
                    self.state["roots"][rp] = {"rcount": r.get("rcount") or 0, "done": False}
            nxt = (cur.get("pagination_reply") or {}).get("next_offset")
            print(f"  [top] page {page}: replies={len(reps)} all_count={cur.get('all_count')} "
                  f"is_end={cur.get('is_end')} roots_known={len(self.state['roots'])}")
            if not reps or cur.get("is_end") or not nxt or nxt == token:
                self.state["top_done"] = True
            else:
                self.state["top_token"] = nxt
            save_state(self.state_path, self.state)

    def crawl_sub(self):
        aid = str(self.ns.oid)
        pending = [rp for rp, v in self.state["roots"].items() if (v.get("rcount") or 0) > 0 and not v.get("done")]
        print(f"  [sub] roots needing sub-replies: {len(pending)}")
        for rp in pending:
            if self.budget_left() <= 0:
                break
            want = self.state["roots"][rp].get("rcount") or 0
            got = 0
            pn = 1
            while pn <= 25:
                url = (f"{SUB}?oid={aid}&type=1&root={rp}&ps=20&pn={pn}"
                       f"&web_location=333.788")
                j = self.fetch(url, os.path.join(self.dir, "sub", f"{rp}_p{pn:02d}.json"))
                if not j or j.get("code") != 0:
                    break
                data = j.get("data") or {}
                reps = data.get("replies") or []
                got += len(reps)
                if not reps or got >= want:
                    break
                pn += 1
            self.state["roots"][rp]["done"] = True
            self.state["roots"][rp]["got"] = got
            save_state(self.state_path, self.state)
            print(f"    root {rp}: got {got}/{want}", flush=True)

    def run(self):
        try:
            self.crawl_top()
            self.crawl_sub()
        except RiskControl:
            print("\n[STOP] risk control (-412). Wait 10-15+ minutes and re-run to resume; "
                  "retrying now restarts the cooldown.")
        except StopIteration as exc:
            print(f"\n[STOP] {exc}. Re-run with a larger --max-requests to continue (state is kept).")
        finally:
            self.close()
        done = sum(1 for v in self.state["roots"].values() if v.get("done"))
        print(f"\nrequests used: {self.state['requests']} | top_done={self.state['top_done']} | "
              f"roots done: {done}/{len(self.state['roots'])}")


def report(ns):
    d = ns.out
    seen, allc = {}, []
    for sub in ("top", "sub"):
        p = os.path.join(d, sub)
        if not os.path.isdir(p):
            continue
        for f in sorted(os.listdir(p)):
            if f.endswith(".json"):
                try:
                    with open(os.path.join(p, f), encoding="utf-8") as fh:
                        harvest(json.load(fh), allc, seen)
                except Exception as exc:  # noqa: BLE001
                    print(f"[skip] {sub}/{f}: {type(exc).__name__} {exc}")
    tops = [c for c in allc if c["level"] == "top"]
    subs = [c for c in allc if c["level"] == "sub"]
    print(f"harvested: {len(allc)} distinct comments ({len(tops)} top-level, {len(subs)} sub-replies)")
    newline = os.path.join(d, "all_comments.jsonl")
    with open(newline, "w", encoding="utf-8") as fh:
        for c in sorted(allc, key=lambda x: -(x.get("like") or 0)):
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print("wrote", newline)
    kws = [k for k in (ns.kw or "").split(",") if k]
    if kws:
        print("\n=== keyword hits ===")
        for c in sorted(allc, key=lambda x: -(x.get("like") or 0)):
            if any(k.lower() in c["msg"].lower() for k in kws):
                print(f"[{c['level']}][like={c['like']}] {c['uname']}: {c['msg'][:300]}")
    print(f"\n=== TOP {ns.top} by like (top-level) ===")
    for c in sorted(tops, key=lambda x: -(x.get("like") or 0))[:ns.top]:
        print(f"[like={c['like']}][rcount={c['rcount']}] {c['uname']}: {c['msg'][:400]}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crawl")
    c.add_argument("--oid", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--mode", type=int, default=2, help="2 = time order (full list)")
    c.add_argument("--sleep", type=float, default=3.0)
    c.add_argument("--max-requests", type=int, default=400)
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    r.add_argument("--kw", default="")
    r.add_argument("--top", type=int, default=40)
    ns = ap.parse_args()
    if ns.cmd == "crawl":
        if ns.sleep < SAFE_FLOOR:
            print(f"[guard] --sleep {ns.sleep} raised to {SAFE_FLOOR}s", file=sys.stderr)
            ns.sleep = SAFE_FLOOR
        Crawler(ns).run()
    else:
        report(ns)


if __name__ == "__main__":
    main()
