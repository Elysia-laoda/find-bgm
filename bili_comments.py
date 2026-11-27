# -*- coding: utf-8 -*-
"""Read-only: pull a bilibili video's public comments and print a filtered report.

Fetches only from api.bilibili.com / www.bilibili.com (public endpoints, GET only),
prints to stdout, writes nothing. No credentials involved.
"""
import hashlib
import ipaddress
import json
import sys
import time
import urllib.parse
import urllib.request
from http.cookiejar import CookieJar

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OID = 116784942288506          # aid of BV18Djs6AEw7
BVID = "BV18Djs6AEw7"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
REFERER = "https://www.bilibili.com/video/" + BVID
ALLOWED_HOSTS = {"www.bilibili.com", "bilibili.com", "api.bilibili.com"}
MAIN = "https://api.bilibili.com/x/v2/reply/wbi/main"

KEYWORDS = ["bgm", "背景音乐", "配乐", "曲子", "曲名", "这首", "歌名", "什么歌", "叫什么",
            "叫什么名字", "名字是", "出处", "原曲", "出自", "交响", "钢琴", "小提琴",
            "大提琴", "管弦", "合唱", "识别", "原声", "ost", "听歌", "找", "知道", "答案"]

MIXIN_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49,
    33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13, 37, 48, 7, 16, 24, 55, 40,
    61, 26, 17, 0, 1, 60, 51, 30, 4, 22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11,
    36, 20, 34, 44, 52,
]


def check_url(url):
    """Only http/https on the expected bilibili hosts; no loopback/private/reserved."""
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


opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))


def get(url, referer=REFERER):
    check_url(url)
    req = urllib.request.Request(url, headers={
        "User-Agent": UA,
        "Referer": referer,
        "Accept": "*/*",
        "Accept-Language": "zh-CN,zh;q=0.9",
    })
    last = None
    for attempt in range(4):
        try:
            with opener.open(req, timeout=20) as resp:
                return resp.read().decode("utf-8", "replace")
        except Exception as exc:  # noqa: BLE001 - retry, then re-raise
            last = exc
            time.sleep(1.2 * (attempt + 1))
    raise last


def mixin_key(img_key, sub_key):
    orig = img_key + sub_key
    return "".join(orig[i] for i in MIXIN_TAB)[:32]


def signed_query(params, mixin):
    params = dict(params)
    params["wts"] = int(time.time())
    query = urllib.parse.urlencode(sorted(params.items()), quote_via=urllib.parse.quote)
    # The wbi signature is defined by bilibili's remote protocol: the server only
    # accepts an md5 digest of (sorted query + mixin key). usedforsecurity=False
    # marks it as a protocol checksum rather than a security primitive.
    rid = hashlib.md5((query + mixin).encode(), usedforsecurity=False).hexdigest()
    return query + "&w_rid=" + rid


def flatten(reply):
    member = reply.get("member") or {}
    content = reply.get("content") or {}
    nested = []
    for nr in reply.get("replies") or []:
        nm = nr.get("member") or {}
        nc = nr.get("content") or {}
        nested.append((nm.get("uname", "?"), nc.get("message", "").replace("\n", " "),
                       nr.get("like", 0)))
    return (member.get("uname", "?"), content.get("message", "").replace("\n", " "),
            reply.get("like", 0), reply.get("ctime", 0), nested)


def fetch_all(mode, max_pages, mixin, label):
    pag = ""
    seen = {}
    for page in range(max_pages):
        params = {
            "oid": str(OID),
            "type": "1",
            "mode": str(mode),
            "pagination_str": pag if pag else '{"offset":""}',
            "plat": "1",
            "web_location": "1315875",
        }
        url = MAIN + "?" + signed_query(params, mixin)
        raw = get(url)
        try:
            j = json.loads(raw)
        except json.JSONDecodeError:
            print(f"  [{label}] page {page+1}: non-JSON: {raw[:200]}", flush=True)
            break
        if j.get("code") != 0:
            print(f"  [{label}] page {page+1}: STOP code={j.get('code')} "
                  f"msg={j.get('message')}", flush=True)
            break
        data = j.get("data") or {}
        if page == 0:
            pinned = []
            if data.get("top"):
                pinned.append(data["top"])
            pinned.extend(data.get("top_replies") or [])
            for p in pinned:
                r = p.get("rpid")
                if r and r not in seen:
                    seen[r] = flatten(p)
        replies = data.get("replies") or []
        for r in replies:
            rp = r.get("rpid")
            if rp and rp not in seen:
                seen[rp] = flatten(r)
        cursor = data.get("cursor") or {}
        nxt = (cursor.get("pagination_reply") or {}).get("next_offset")
        if page % 10 == 0 or not replies:
            print(f"  [{label}] page {page+1}: +{len(replies)} collected={len(seen)} "
                  f"is_end={cursor.get('is_end')}", flush=True)
        if not replies or cursor.get("is_end") or not nxt or nxt == pag:
            break
        pag = nxt
        time.sleep(0.4)
    return seen


def search_videos(mixin, keyword, pages=2):
    """Search bilibili videos by keyword; print title/author/desc so a BGM credit can be spotted."""
    url_base = "https://api.bilibili.com/x/web-interface/wbi/search/type?"
    for page in range(1, pages + 1):
        params = {
            "search_type": "video",
            "keyword": keyword,
            "page": str(page),
            "page_size": "20",
            "order": "totalrank",
            "platform": "pc",
            "web_location": "1430654",
        }
        j = json.loads(get(url_base + signed_query(params, mixin),
                           referer="https://search.bilibili.com/"))
        if j.get("code") != 0:
            print(f"search page {page}: code={j.get('code')} msg={j.get('message')}")
            return
        results = (j.get("data") or {}).get("result") or []
        for r in results:
            title = (r.get("title") or "").replace('<em class="keyword">', "").replace("</em>", "")
            desc = (r.get("description") or "").replace('<em class="keyword">', "").replace("</em>", "")
            print(f"\n[{r.get('bvid')}] {title}\n  up={r.get('author')} play={r.get('play')}\n  desc={desc[:200]}")
        time.sleep(0.5)


def main():
    get("https://www.bilibili.com/", referer="https://www.bilibili.com/")  # seed buvid3
    nav = json.loads(get("https://api.bilibili.com/x/web-interface/nav",
                         referer="https://www.bilibili.com/"))
    imgs = nav.get("data", {}).get("wbi_img", {})
    img = imgs.get("img_url", "").rsplit("/", 1)[-1].split(".")[0]
    sub = imgs.get("sub_url", "").rsplit("/", 1)[-1].split(".")[0]
    if not img or not sub:
        raise SystemExit("no wbi keys: " + json.dumps(nav)[:200])
    mixin = mixin_key(img, sub)
    print("wbi ready", flush=True)

    if len(sys.argv) > 1 and sys.argv[1] == "search":
        for kw in sys.argv[2:]:
            print(f"\n######## search: {kw} ########")
            search_videos(mixin, kw)
        return

    collected = {}
    collected.update(fetch_all(3, 30, mixin, "hot"))
    collected.update(fetch_all(2, 140, mixin, "time"))
    print(f"\nTOTAL distinct top-level comments collected: {len(collected)}", flush=True)

    rows = sorted(collected.values(), key=lambda r: r[2] or 0, reverse=True)

    print("\n=== TOP 40 BY LIKE (incl. pinned) ===")
    for uname, msg, like, ctime, nested in rows[:40]:
        print(f"[like={like}] {uname}: {msg}")
        for nu, nm, nl in nested:
            print(f"    -> [{nl}] {nu}: {nm}")

    print("\n=== KEYWORD HITS ===")
    hits = 0
    for uname, msg, like, ctime, nested in rows:
        blob = (msg + " || " + " || ".join(n[1] for n in nested)).lower()
        if any(k in blob for k in KEYWORDS):
            hits += 1
            print(f"[like={like}] {uname}: {msg}")
            for nu, nm, nl in nested:
                if any(k in nm.lower() for k in KEYWORDS):
                    print(f"    -> [{nl}] {nu}: {nm}")
    print(f"(keyword hits: {hits})")


if __name__ == "__main__":
    main()
