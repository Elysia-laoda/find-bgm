# -*- coding: utf-8 -*-
"""Bilibili comments without ever touching cookies.

Two paths, deliberately separated:

  * anonymous  -- this script signs and fetches the API itself. Logged out you only ever see the
                  first few hot comments (all_count can be 2381 while you get 6).
  * browser    -- "url" prints a wbi-signed API URL; open it in the logged-in browser window and
                  the browser attaches the login state. Cookies never leave the browser, never
                  reach this script, never land on disk.

Subcommands
    view  BV...                              -> aid / cid / title / comment count
    hot   BV... [--pages N] [--save-json D]  -> anonymous comment pages (mode=3) + keyword hits
    url   BV... [--mode 2|3] [--offset JSON] -> signed API URL for the logged-in browser
    parse PATH [--json]                      -> report from a browser capture export or raw JSONs

Pacing: ~25 requests / 20 s trips risk control (HTTP 412, IP-level, 10-15 min cooldown, and
retrying restarts the clock). Default sleep is 3.0 s per page; do not lower it for bulk pulls.
"""
import argparse
import hashlib
import ipaddress
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from http.cookiejar import CookieJar

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
ALLOWED_HOSTS = {"www.bilibili.com", "bilibili.com", "api.bilibili.com", "search.bilibili.com"}
MAIN = "https://api.bilibili.com/x/v2/reply/wbi/main"
VIEW = "https://api.bilibili.com/x/web-interface/view"
DEFAULT_KW = ["bgm", "背景音乐", "配乐", "曲子", "曲名", "歌名", "什么歌", "名字", "出处",
              "原曲", "出自", "识别", "原声", "ost", "听歌识曲", "答案"]
MIXIN_TAB = [46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49,
             33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13, 37, 48, 7, 16, 24, 55, 40,
             61, 26, 17, 0, 1, 60, 51, 30, 4, 22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11,
             36, 20, 34, 44, 52]

_opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))


def check_url(url):
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https"):
        raise ValueError("scheme not allowed: " + p.scheme)
    host = (p.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise ValueError("host not allowed: " + host)
    for ip_text in {host}:
        try:
            ip = ipaddress.ip_address(ip_text)
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_reserved or ip.is_link_local:
            raise ValueError("private/reserved rejected: " + ip_text)
    return url


def get(url, referer="https://www.bilibili.com/"):
    check_url(url)
    req = urllib.request.Request(url, headers={
        "User-Agent": UA, "Referer": referer,
        "Accept": "*/*", "Accept-Language": "zh-CN,zh;q=0.9",
    })
    last = None
    for attempt in range(3):
        try:
            with _opener.open(req, timeout=20) as resp:
                return resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            if exc.code in (412, 429):
                raise SystemExit(
                    f"HTTP {exc.code} from bilibili: risk control (IP-level, 10-15 min cooldown).\n"
                    "  Stop and wait; probing during the cooldown RESTARTS the clock.\n"
                    "  A bare API call without a seeded buvid3 cookie gets 412 immediately, so\n"
                    "  make sure seed() ran first (it does: main() calls it before any API call)."
                ) from exc
            last = exc
            time.sleep(2.0 * (attempt + 1))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2.0 * (attempt + 1))
    raise last


def mixin_key(img_key, sub_key):
    orig = img_key + sub_key
    return "".join(orig[i] for i in MIXIN_TAB)[:32]


def seed():
    """Fetch the homepage with the cookie jar so buvid3 exists; without it the API answers 412."""
    get("https://www.bilibili.com/")


def wbi():
    """Read the rotating wbi keys and return the mixin key (seeds buvid3 if not done yet)."""
    seed()
    nav = json.loads(get("https://api.bilibili.com/x/web-interface/nav"))
    imgs = (nav.get("data") or {}).get("wbi_img") or {}
    img = (imgs.get("img_url") or "").rsplit("/", 1)[-1].split(".")[0]
    sub = (imgs.get("sub_url") or "").rsplit("/", 1)[-1].split(".")[0]
    if not img or not sub:
        raise SystemExit("no wbi keys (nav said: " + json.dumps(nav)[:200] + ")")
    return mixin_key(img, sub)


def signed(url_base, params, mixin):
    params = dict(params)
    params["wts"] = int(time.time())
    query = urllib.parse.urlencode(sorted(params.items()), quote_via=urllib.parse.quote)
    # wbi is a remote protocol: the server accepts md5(sorted query + mixin key) only.
    rid = hashlib.md5((query + mixin).encode(), usedforsecurity=False).hexdigest()
    return url_base + "?" + query + "&w_rid=" + rid


def resolve_short(url):
    """Follow a b23.tv (or any) short link and return the BV id it lands on.

    b23.tv is the one non-bilibili host this script talks to; the redirect is followed by urllib
    and the landing URL must contain a BV id, otherwise nothing is returned.
    """
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        final = resp.geturl()
    m = re.search(r"(BV[0-9A-Za-z]{10})", final)
    if not m:
        raise SystemExit("no BV id in the redirect target: " + final[:200])
    print(f"# {url} -> {final[:120]}", file=sys.stderr)
    return m.group(1)


def video_info(bvid):
    """aid/cid/title for a BV id. The view API 412s on flagged or foreign egress IPs, so fall
    back to the video page HTML (__INITIAL_STATE__), which is served on the normal host."""
    try:
        j = json.loads(get(VIEW + "?bvid=" + bvid))
        if j.get("code") == 0:
            d = j["data"]
            return {"aid": d["aid"], "cid": d["cid"], "title": d.get("title", ""),
                    "pages": len(d.get("pages") or []), "desc": (d.get("desc") or "")[:200],
                    "source": "api"}
        note = f"view API code={j.get('code')} msg={j.get('message')}"
    except SystemExit as exc:                     # 412 handler
        note = str(exc).splitlines()[0]
    html = get(f"https://www.bilibili.com/video/{bvid}/")
    aid = re.search(r'"aid":\s*(\d+)', html)
    cid = re.search(r'"cid":\s*(\d+)', html)
    title = re.search(r'<h1[^>]*title="([^"]*)"', html) or re.search(r'"title":"([^"]{2,80})"', html)
    if not aid:
        raise SystemExit(f"cannot resolve aid for {bvid}: {note}")
    return {"aid": int(aid.group(1)), "cid": int(cid.group(1)) if cid else None,
            "title": title.group(1) if title else "", "pages": None, "desc": "",
            "source": "page-html", "note": note}


def pagination_str(offset=""):
    """pagination_str wants a JSON object; cursor.pagination_reply.next_offset is the BARE token.

    Passing the token through unchanged returns code=-400 (请求错误) -- measured 2026-10-10 with a
    logged-in browser. The old ZCode script passed it raw, which never showed up because a
    logged-out client never advances past page 1.
    """
    return json.dumps({"offset": offset or ""}, ensure_ascii=False)


def flatten(reply):
    member = reply.get("member") or {}
    content = reply.get("content") or {}
    nested = [((nr.get("member") or {}).get("uname", "?"),
               ((nr.get("content") or {}).get("message", "")).replace("\n", " "),
               nr.get("like", 0)) for nr in (reply.get("replies") or [])]
    return {"uname": member.get("uname", "?"),
            "msg": (content.get("message") or "").replace("\n", " "),
            "like": reply.get("like", 0), "rpid": reply.get("rpid"), "ctime": reply.get("ctime", 0),
            "nested": nested}


def collect(obj, seen, pages, _depth=0):
    """Tolerant walk: any dict that carries a replies list or a reply cursor is comment data.

    Capture exports often store a response body as a JSON *string* rather than nested objects,
    so strings that look like a JSON document are parsed and walked too (depth-limited).
    """
    if isinstance(obj, str):
        s = obj.strip()
        if _depth < 24 and len(s) > 40 and s[0] in "{[":
            try:
                collect(json.loads(s), seen, pages, _depth + 1)
            except Exception:  # noqa: BLE001 - not a JSON body, ignore
                pass
        return
    if isinstance(obj, dict):
        if isinstance(obj.get("replies"), list) or isinstance(obj.get("cursor"), dict):
            pages.append(obj)
            for r in obj.get("replies") or []:
                if isinstance(r, dict) and r.get("rpid"):
                    seen.setdefault(r["rpid"], flatten(r))
            for r in (obj.get("top_replies") or []) + ([obj["top"]] if obj.get("top") else []):
                if isinstance(r, dict) and r.get("rpid"):
                    seen.setdefault(r["rpid"], flatten(r))
        for v in obj.values():
            collect(v, seen, pages, _depth)
    elif isinstance(obj, list):
        for v in obj:
            collect(v, seen, pages, _depth)


def report(seen, kws, top_n=30):
    rows = sorted(seen.values(), key=lambda r: r.get("like") or 0, reverse=True)
    print(f"\n=== collected {len(rows)} distinct top-level comments ===")
    for r in rows[:top_n]:
        print(f"[like={r['like']}] {r['uname']}: {r['msg']}")
        for nu, nm, nl in r["nested"]:
            print(f"    -> [{nl}] {nu}: {nm}")
    hits = 0
    print("\n=== keyword hits ===")
    for r in rows:
        blob = (r["msg"] + " || " + " || ".join(n[1] for n in r["nested"])).lower()
        if any(k in blob for k in kws):
            hits += 1
            print(f"[like={r['like']}] {r['uname']}: {r['msg']}")
            for nu, nm, nl in r["nested"]:
                if any(k in nm.lower() for k in kws):
                    print(f"    -> [{nl}] {nu}: {nm}")
    print(f"(keyword hits: {hits})")


def cmd_hot(ns):
    if ns.oid:
        info = {"aid": int(ns.oid), "cid": None, "title": "", "pages": None}
        print(f"oid={info['aid']} (given directly; no view lookup)")
    else:
        info = video_info(ns.bvid)
        print(f"{ns.bvid} aid={info['aid']} cid={info['cid']} pages={info['pages']}\n{info['title']}")
        if info.get("note"):
            print(f"[note] view API said: {info['note']}")
    mixin = wbi()
    seen, pages, token = {}, [], ""
    for page in range(ns.pages):
        params = {"oid": str(info["aid"]), "type": "1", "mode": str(ns.mode),
                  "pagination_str": pagination_str(token), "plat": "1",
                  "web_location": "1315875"}
        raw = get(signed(MAIN, params, mixin),
                  referer=f"https://www.bilibili.com/video/{ns.bvid or 'av' + str(info['aid'])}")
        if ns.save_json:
            os.makedirs(ns.save_json, exist_ok=True)
            with open(os.path.join(ns.save_json, f"page{page + 1:03d}.json"), "w", encoding="utf-8") as fh:
                fh.write(raw)
        try:
            j = json.loads(raw)
        except json.JSONDecodeError:
            print(f"  page {page + 1}: non-JSON: {raw[:200]}")
            break
        if j.get("code") != 0:
            print(f"  page {page + 1}: STOP code={j.get('code')} msg={j.get('message')}")
            if j.get("code") in (-412, -352):
                print("  -> risk control. Stop, wait 10-15 min, and do NOT retry: retries restart the clock.")
            break
        data = j.get("data") or {}
        collect(data, seen, pages)
        cur = data.get("cursor") or {}
        nxt = (cur.get("pagination_reply") or {}).get("next_offset")
        print(f"  page {page + 1}: all_count={cur.get('all_count')} "
              f"is_end={cur.get('is_end')} collected={len(seen)}")
        if not (data.get("replies") or []) or cur.get("is_end") or not nxt or nxt == token:
            break
        token = nxt
        time.sleep(ns.sleep)
    if ns.save_json:
        print("raw pages saved to", ns.save_json)
    report(seen, [k for k in (ns.kw or "").split(",") if k] or DEFAULT_KW)


def cmd_url(ns):
    if ns.oid:
        aid, title = int(ns.oid), ""
    elif ns.bvid:
        info = video_info(ns.bvid)
        aid, title = info["aid"], info.get("title", "")
    else:
        raise SystemExit("give a BV id or --oid <aid>")
    params = {"oid": str(aid), "type": "1", "mode": str(ns.mode),
              "pagination_str": ns.offset, "plat": "1", "web_location": "1315875"}
    print(signed(MAIN, params, wbi()))
    print(f"# aid={aid} {title}", file=sys.stderr)
    print("# open in the LOGGED-IN browser tab; the browser attaches its own login state.",
          file=sys.stderr)
    print("# one page per open. Advance with the next_offset you read from the JSON body.",
          file=sys.stderr)
    print("# keep >= 3 s between opens; a burst gets the IP throttled for hours.", file=sys.stderr)


def cmd_parse(ns):
    paths = []
    if os.path.isdir(ns.path):
        for root, _dirs, files in os.walk(ns.path):
            paths += [os.path.join(root, f) for f in files if f.lower().endswith(".json")]
    else:
        paths = [ns.path]
    seen, pages = {}, []
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                collect(json.load(fh), seen, pages)
        except Exception as exc:  # noqa: BLE001
            print(f"[skip] {p}: {type(exc).__name__} {exc}")
    print(f"parsed {len(paths)} file(s): {len(pages)} comment pages, {len(seen)} distinct comments")
    for pg in pages:
        cur = pg.get("cursor") or {}
        nxt = (cur.get("pagination_reply") or {}).get("next_offset")
        if cur or nxt:
            print(f"  all_count={cur.get('all_count')} is_end={cur.get('is_end')} next_offset={nxt}")
    report(seen, [k for k in (ns.kw or "").split(",") if k] or DEFAULT_KW, top_n=ns.top)
    if ns.json:
        print("JSON " + json.dumps(list(seen.values()), ensure_ascii=False)[:200000])


def main():
    ap = argparse.ArgumentParser(description="bilibili comments (cookie-free)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("resolve", help="b23.tv short link -> BV id")
    r.add_argument("url")
    v = sub.add_parser("view"); v.add_argument("bvid")
    h = sub.add_parser("hot")
    h.add_argument("bvid", nargs="?")
    h.add_argument("--oid", default="", help="aid; skips the view lookup when the API is blocked")
    h.add_argument("--pages", type=int, default=3)
    h.add_argument("--mode", type=int, default=3, help="3=hot, 2=time")
    h.add_argument("--sleep", type=float, default=3.0)
    h.add_argument("--save-json", default="")
    h.add_argument("--kw", default="")
    u = sub.add_parser("url")
    u.add_argument("bvid", nargs="?")
    u.add_argument("--oid", default="", help="aid, if you already read it from the page")
    u.add_argument("--mode", type=int, default=2, help="2=time, 3=hot")
    u.add_argument("--offset", default='{"offset":""}', help="cursor.next_offset from the last page")
    p = sub.add_parser("parse")
    p.add_argument("path")
    p.add_argument("--kw", default="")
    p.add_argument("--top", type=int, default=30)
    p.add_argument("--json", action="store_true")
    ns = ap.parse_args()
    if getattr(ns, "sleep", None) is not None and ns.sleep < 2.5:
        print(f"[guard] --sleep {ns.sleep} is below the safe floor; using 2.5 s. "
              "Bursting bilibili gets the IP throttled for HOURS.", file=sys.stderr)
        ns.sleep = 2.5
    if ns.cmd not in ("parse", "resolve"):
        seed()                      # buvid3 first: an unseeded API call is an instant 412
    if ns.cmd == "resolve":
        bvid = resolve_short(ns.url)
        print(bvid)
        info = video_info(bvid)
        print(json.dumps(info, ensure_ascii=False, indent=2))
    elif ns.cmd == "view":
        info = video_info(ns.bvid)
        print(json.dumps(info, ensure_ascii=False, indent=2))
    elif ns.cmd == "hot":
        cmd_hot(ns)
    elif ns.cmd == "url":
        cmd_url(ns)
    elif ns.cmd == "parse":
        cmd_parse(ns)


if __name__ == "__main__":
    main()
