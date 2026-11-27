# -*- coding: utf-8 -*-
"""Merge top-level comment pages and nested-reply pages into one dataset, then print a digest.

Usage
    python bili_report.py --top <dir> [--nested <dir>] [--out merged.json] [--nested-limit 0]

Inputs are the raw JSON pages saved by bili_browser.py:
  * top-level pages:  data.replies  (+ data.top / data.top_replies pinned, if present)
  * nested pages (x/v2/reply/reply): data.replies, each item carrying its root rpid
Output: merged JSON plus a compact reading digest (roots sorted by likes, nested under each root).
"""
import argparse
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load(dirpath):
    out = []
    if not dirpath:
        return out
    for name in sorted(os.listdir(dirpath)):
        if not name.lower().endswith(".json"):
            continue
        try:
            with open(os.path.join(dirpath, name), encoding="utf-8") as fh:
                out.append((name, json.load(fh)))
        except Exception as exc:
            print(f"[skip] {name}: {type(exc).__name__} {exc}", file=sys.stderr)
    return out


def brief(reply):
    member = reply.get("member") or {}
    content = reply.get("content") or {}
    msg = (content.get("message") or "").replace(chr(10), " ")
    return {"rpid": reply.get("rpid"), "root": reply.get("root"),
            "uname": member.get("uname", "?"), "mid": member.get("mid"),
            "like": reply.get("like", 0), "ctime": reply.get("ctime", 0), "msg": msg,
            "rcount": reply.get("rcount", 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", required=True)
    ap.add_argument("--nested")
    ap.add_argument("--out")
    ap.add_argument("--nested-limit", type=int, default=0, help="0 = print all nested replies")
    ns = ap.parse_args()

    roots, order, all_count, is_end = {}, [], None, None
    for name, j in load(ns.top):
        data = j.get("data") or {}
        cur = data.get("cursor") or {}
        if cur.get("all_count") is not None:
            all_count = cur.get("all_count")
        if cur.get("is_end") is not None:
            is_end = cur.get("is_end")
        pinned = ([data["top"]] if data.get("top") else []) + (data.get("top_replies") or [])
        for r in list(data.get("replies") or []) + pinned:
            if not isinstance(r, dict) or not r.get("rpid"):
                continue
            if r["rpid"] not in roots:
                roots[r["rpid"]] = brief(r)
                roots[r["rpid"]]["nested"] = [brief(x) for x in (r.get("replies") or [])]
                roots[r["rpid"]]["pinned"] = any(r is x for x in pinned)
                order.append(r["rpid"])

    for name, j in load(ns.nested):
        for r in ((j.get("data") or {}).get("replies") or []):
            if not isinstance(r, dict) or not r.get("rpid"):
                continue
            b = brief(r)
            key = b.get("root") or 0
            target = roots.get(key)
            if target is None:
                target = roots.setdefault(key, {"rpid": key, "uname": "(root not in top pages)",
                                                "like": 0, "msg": "", "nested": [], "rcount": 0,
                                                "pinned": False})
                order.append(key)
            if all(x["rpid"] != b["rpid"] for x in target["nested"]):
                target["nested"].append(b)

    rows = [roots[k] for k in order]
    nested_total = sum(len(r["nested"]) for r in rows)
    print(f"roots={len(rows)}  nested={nested_total}  total={len(rows) + nested_total}  "
          f"all_count={all_count}  is_end={is_end}")
    print("(all_count counts nested replies too; if the sum differs, report the gap)")
    print()
    for r in sorted(rows, key=lambda x: -(x.get("like") or 0)):
        tag = " [pinned]" if r.get("pinned") else ""
        print(f"[like={r.get('like')} rcount={r.get('rcount')}]{tag} {r.get('uname')}: {r.get('msg')}")
        shown = r["nested"] if ns.nested_limit <= 0 else r["nested"][:ns.nested_limit]
        for n in sorted(shown, key=lambda x: -(x.get("like") or 0)):
            print(f"    -> [like={n.get('like')}] {n.get('uname')}: {n.get('msg')}")
        if ns.nested_limit > 0 and len(r["nested"]) > ns.nested_limit:
            print(f"    ... (+{len(r['nested']) - ns.nested_limit} more)")

    if ns.out:
        with open(ns.out, "w", encoding="utf-8") as fh:
            json.dump({"all_count": all_count, "is_end": is_end, "roots": rows}, fh,
                      ensure_ascii=False, indent=1)
        print(f"wrote {ns.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
