#!/usr/bin/env python3
"""Qualifier coverage of the AIR pipeline suite against the syntax of the PTX ISA (9.5).

isa_syntax.json holds the "Syntax" blocks of the ISA's instruction sections (9.7.*), as printed in the PTX ISA
document: instruction templates such as `add{.sat}.type2  d, a, b;` and the qualifier sets they use
(`.type2 = { .u32, .u16x2, ... };`). `--import ISA.html` rebuilds it from the HTML edition of the ISA document.

Each template is read as a chain of elements: the opcode, then literal qualifiers, optional ones (`{.sat}`) and
qualifier sets (`.type2`, `{.rnd}`; a set may name other sets). A case instruction uses a template when its qualifiers
can be assigned to the template's elements one to one (in any order: the ISA does not fix the order everywhere) with
every required element used. The unit of coverage is a value of an element of a template: `.u16x2` of `.type2` of the
second `add` template of 9.7.1.1. A value is covered when some instruction of some case uses that template with it.

    python3 synqual.py                 # summary by section group, then the uncovered values by section
    python3 synqual.py -s 9.7.1.1      # one section: every template, element and value, covered or not
    python3 synqual.py --import isa.html
"""
import argparse
import collections
import html
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SYNTAX = os.path.join(HERE, "isa_syntax.json")
CASES = os.path.join(HERE, "cases")
sys.path.insert(0, HERE)
from featcov import instructions  # noqa: E402


def import_html(path):
    s = open(path, encoding="utf8").read()
    secs = [(m.start(), m.group(1), re.sub("<[^>]+>", "", m.group(2))) for m in re.finditer(
        r'<h[2-6]>\s*<span class="section-number">(9\.7\.[0-9.]+?)\.? </span><a[^>]*>(.*?)</a>', s, re.S)]
    ver = re.search(r"<title>.*?PTX ISA ([0-9.]+)", s)
    out = []
    for i, (pos, num, title) in enumerate(secs):
        body = s[pos:secs[i + 1][0] if i + 1 < len(secs) else len(s)]
        j = body.find('<p class="rubric">Syntax</p>')
        if j < 0:
            continue
        k = body.find('<p class="rubric">', j + 10)
        blk = body[j:k if k > 0 else len(body)]
        pres = [html.unescape(re.sub("<[^>]+>", "", p)) for p in re.findall(r"<pre>(.*?)</pre>", blk, re.S)]
        out.append({"sec": num, "title": html.unescape(title), "syntax": "\n".join(pres)})
    return {"source": "PTX ISA %s, the Syntax blocks of section 9.7" % (ver.group(1) if ver else "?"),
            "sections": out}


# ------------------------------------------------------------------------------------------------ syntax blocks
def parse_block(text):
    """templates as lists of (element name, optional, values); a set name takes the values of its nearest definition
    after the template (the ISA defines a section's sets after the templates that use them, and redefines .dtype and
    the like per group of templates), else the nearest one before it"""
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    defs = []  # (position, name, values)
    for m in re.finditer(r"((?:\.[\w:]+\s*=\s*)+)\{([^}]*)\}", text, re.S):
        vals = [v.strip().lstrip(".") for v in m.group(2).replace("\n", " ").split(",")]
        for name in re.findall(r"\.[\w:]+", m.group(1)):
            defs.append((m.start(), name, [v for v in vals if re.match(r"^[\w:]+$", v)]))
    templates = []
    pos = 0
    for line in text.split("\n"):
        lpos = pos
        pos += len(line) + 1
        if re.match(r"^\s*\.[\w:]+\s*=", line):
            continue
        m = re.match(r"^\s*([a-z][a-z0-9_]*((?:\{?\.[\w:]+\}?)*))\s", line + " ")
        if not m or m.group(1) in ("where", "if", "for", "else", "and", "or"):
            continue
        chain = m.group(1)
        if "." not in chain and "{" not in chain:
            if not re.match(r"^\s*[a-z][a-z0-9_]*\s+[\[{%a-z_]", line):
                continue
        op = re.match(r"[a-z][a-z0-9_]*", chain).group(0)
        elems = [("op", False, [op])]
        # {.a.b}: a group of optional qualifiers (each counted optional)
        for em in re.finditer(r"\{((?:\.[\w:]+)+)\}|(\.[\w:]+)", chain[len(op):]):
            if em.group(1):
                for q in re.findall(r"\.[\w:]+", em.group(1)):
                    elems.append((q, True, None, lpos))
            else:
                elems.append((em.group(2), False, None, lpos))
        templates.append(elems)
    return templates, defs


def lookup(name, at, defs):
    after = [d for d in defs if d[1] == name and d[0] > at]
    if after:
        return after[0][2]
    before = [d for d in defs if d[1] == name and d[0] < at]
    return before[-1][2] if before else None


def expand(name, at, defs, seen=()):
    vals = lookup(name, at, defs)
    if vals is None or name in seen:
        return [name.lstrip(".")]
    out = []
    for v in vals:
        out += expand("." + v, at, defs, seen + (name,)) if lookup("." + v, at, defs) is not None else [v]
    return out


def resolve(templates, defs):
    res = []
    for t in templates:
        r = [t[0]]
        for name, opt, _, at in t[1:]:
            r.append((name, opt, expand(name, at, defs)))
        res.append(r)
    return res


# ------------------------------------------------------------------------------------------------ matching
def assign(parts, elems):
    """an assignment of the qualifier parts to element indices (each element at most once), every required element
    used; parts may be split at a dot when a value spans two (".L2::cache_hint" is one part, ".b1024.b64" two)"""
    n = len(elems)
    best = None

    def rec(i, used, acc):
        nonlocal best
        if best is not None:
            return
        if i == len(parts):
            if all(used[k] or elems[k][1] for k in range(n)):
                best = list(acc)
            return
        p = parts[i]
        for k in range(n):
            if not used[k] and p in elems[k][2]:
                used[k] = True
                acc.append((k, p))
                rec(i + 1, used, acc)
                acc.pop()
                used[k] = False
                if best is not None:
                    return

    rec(0, [False] * n, [])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--import", dest="imp")
    ap.add_argument("-s", dest="sec")
    ap.add_argument("--list", action="store_true", help="print every uncovered value")
    a = ap.parse_args()
    if a.imp:
        d = import_html(a.imp)
        json.dump(d, open(SYNTAX, "w"), indent=1)
        print("%d sections written to %s (%s)" % (len(d["sections"]), SYNTAX, d["source"]))
        return 0
    data = json.load(open(SYNTAX))
    secs = []
    for sec in data["sections"]:
        tpl, defs = parse_block(sec["syntax"])
        secs.append((sec["sec"], sec["title"], resolve(tpl, defs)))
    by_op = collections.defaultdict(list)
    for root, _, files in os.walk(CASES):
        for fn in sorted(files):
            if fn.endswith(".ptx"):
                p = os.path.relpath(os.path.join(root, fn), CASES)
                for base, mods, tys, ops in instructions(open(os.path.join(root, fn)).read()):
                    by_op[base].append((p, mods + tys))
    # covered[(sec, ti, ei)] = set of values
    covered = collections.defaultdict(set)
    tused = set()
    for sec, title, tpls in secs:
        for ti, t in enumerate(tpls):
            op = t[0][2][0]
            for case, parts in by_op.get(op, []):
                asg = assign(parts, t[1:])
                if asg is None:
                    continue
                tused.add((sec, ti))
                for k, v in asg:
                    covered[(sec, ti, k + 1)].add(v)
    groups = collections.OrderedDict()
    missing = []
    for sec, title, tpls in secs:
        g = ".".join(sec.split(".")[:3])
        st = groups.setdefault(g, [0, 0, 0, 0])
        for ti, t in enumerate(tpls):
            st[3] += 1
            st[2] += (sec, ti) in tused
            for ei, (name, opt, vals) in enumerate(t):
                if ei == 0:
                    continue
                for v in dict.fromkeys(vals):
                    st[1] += 1
                    if v in covered[(sec, ti, ei)]:
                        st[0] += 1
                    else:
                        missing.append((sec, title, ti, name, v))
                    if a.sec == sec:
                        print("  %s #%d %-24s %-28s %s" % (sec, ti, name, v,
                                                        "ok" if v in covered[(sec, ti, ei)] else "-"))
    tot = [sum(x[i] for x in groups.values()) for i in range(4)]
    print("%-8s %12s %12s" % ("section", "values", "templates"))
    for g in sorted(groups, key=lambda x: [int(y) for y in x.split(".")]):
        v = groups[g]
        print("%-8s %5d / %5d  %4d / %4d" % (g, v[0], v[1], v[2], v[3]))
    print("qualifier values covered: %d / %d; templates used: %d / %d" % tuple(tot))
    if a.list:
        cur = None
        for sec, title, ti, name, v in missing:
            if sec != cur:
                print("%s %s" % (sec, title))
                cur = sec
            print("    #%d %-24s %s" % (ti, name, v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
