"""Drift by inverting the rules: take a conforming (gold) text and write one or more of its spans the way the rules forbid.

Each corruptor finds spans in the gold and proposes (start, end, drifted_text, family). `corrupt()` picks 1 to 3
non-overlapping spans from the auto-fix families, or exactly one from the flag-only lexicon families, and returns the
drifted input. build_pairs.py then verifies the pair against gtnorm: fix(input) == gold, or for the flag-only families
check(input) flags the span with the gold form as its suggestion. Unverified pairs are dropped and counted.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
SMALL = ONES[2:10]


def words(n: int) -> str:
    """English number words: 21 -> twenty-one, 150 -> one hundred and fifty, 1500 -> one thousand five hundred."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else "-" + ONES[n % 10])
    if n < 1000:
        return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " and " + words(n % 100))
    for scale, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= scale:
            rest = n % scale
            head = words(n // scale) + " " + name
            if rest == 0:
                return head
            return head + (" and " if rest < 100 else " ") + words(rest)
    raise ValueError(n)


def to_int(s: str):
    s = s.replace(",", "")
    return int(s) if s.isdigit() else None


NUM = r"\d[\d,]*(?:\.\d+)?"
SCALE = r"(?: (million|billion|trillion))?"
B = r"(?<![\w.,])"  # number start boundary


def cands(gold: str, rnd: random.Random):
    """Yield (start, end, replacement, family) for every span of the gold that can be drifted."""
    g = gold
    # --- currency ---------------------------------------------------------------------------------------------------
    for m in re.finditer(rf"([$€£])({NUM}){SCALE}(?![\w,])", g):
        sym, n, sc = m.group(1), m.group(2), m.group(3)
        word = {"$": "dollars", "€": "euros", "£": None}[sym]
        code = {"$": "USD", "€": "EUR", "£": "GBP"}[sym]
        amt = n + (f" {sc}" if sc else "")
        opts = [f"{code} {amt}"]
        if word:
            opts += [f"{amt} {word}"] * 2
            iv = to_int(n)
            if iv is not None and 2 <= iv <= 999 and not sc and "." not in n:
                opts.append(f"{words(iv)} {word}")
        if sym == "$":
            opts.append(f"US${amt}")
        if not sc and sym != "£":
            opts.append(f"{n}{sym}")
        if sc:
            opts.append(f"{sym}{n}{ {'million': 'M', 'billion': 'bn', 'trillion': 'tn'}[sc] }")
            if sc in ("million", "billion") and "." not in n:
                opts.append(f"{n} {sym}1 {sc}")  # the old money-in-words bug (CUR-010)
        yield m.start(), m.end(), rnd.choice(opts), "currency"
    for m in re.finditer(rf"{B}({NUM}){SCALE} NIS\b", g):
        n, sc = m.group(1), m.group(2)
        amt = n + (f" {sc}" if sc else "")
        opts = [f"{amt} shekels", f"{amt} shekels", f"{amt} ILS", f"NIS {amt}"]
        if sc in ("million", "billion") and "." not in n:
            opts.append(f"{n} 1 {sc} NIS")  # the old money-in-words bug (CUR-010)
        if not sc:
            opts += [f"₪{n}", f"{n}NIS"]
            iv = to_int(n)
            if iv is not None and 2 <= iv <= 999 and "." not in n:
                opts.append(f"{words(iv)} shekels")
        yield m.start(), m.end(), rnd.choice(opts), "currency"
    # --- times and dates --------------------------------------------------------------------------------------------
    for m in re.finditer(r"\b(\d{1,2}(?::\d\d)?) (AM|PM)\b", g):
        t, ap = m.group(1), m.group(2)
        rest = g[m.end():]
        opts = [f"{t}{ap.lower()}", f"{t} {ap.lower()}", f"{t}{ap}"]
        end = m.end()
        if rest == ".":
            opts += [f"{t} {ap[0].lower()}.m.", f"{t} {ap[0]}.M."]
            dotted = True
        elif not rest.startswith("."):
            dotted = rest[:1] in ("", " ", ",") and not re.match(r" [A-Z]", rest)
            if dotted:
                opts.append(f"{t} {ap[0].lower()}.m.")
        choice = rnd.choice(opts)
        if choice.endswith(".m.") or choice.endswith(".M."):
            if rest == ".":
                end = m.end() + 1  # "7 PM." <- "7 p.m." (the sentence-final stop is absorbed)
        yield m.start(), end, choice, "time"
    for m in re.finditer(r"\b(at|by|until|from|around|before|after) (\d{1,2}) (o'clock|tonight|in the (?:morning|afternoon|evening))", g):
        iv = int(m.group(2))
        if 1 <= iv <= 12:
            yield m.start(2), m.end(2), words(iv), "time"
    for m in re.finditer(r"\b(\d{1,2}) o'clock\b", g):
        iv = int(m.group(1))
        if 1 <= iv <= 12:
            yield m.start(1), m.end(1), words(iv), "time"
    for m in re.finditer(r"\b(January|February|March|April|May|June|July|August|September|October|November|December) (\d{1,2})\b(?![:\d])", g):
        d = int(m.group(2))
        if 1 <= d <= 31:
            suf = "th" if 11 <= d <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
            yield m.start(2), m.end(2), f"{d}{suf}", "date"
    # --- numbers ----------------------------------------------------------------------------------------------------
    for m in re.finditer(rf"{B}(\d+(?:\.\d+)?)%", g):
        n = m.group(1)
        opts = [f"{n} percent", f"{n} percent", f"{n} per cent", f"{n} %"]
        iv = to_int(n)
        if iv is not None and 10 <= iv <= 100 and m.start() > 0:
            opts.append(f"{words(iv)} percent")
        yield m.start(), m.end(), rnd.choice(opts), "percent"
    for m in re.finditer(rf"{B}(\d{{1,3}}(?:,\d{{3}})+|\d{{2,3}})(?: (million|billion))?(?![\w.,:%/-]|,\d| ?(?:AM|PM)\b)", g):
        iv = to_int(m.group(1))
        if iv is None or iv < 10 or m.start() == 0:
            continue
        if re.search(r"[$€£#]\s*$|\b(?:version|v|room|page|chapter|route|bus|line|number|no\.|episode|season|psalm|verse|section|part|floor|gate|platform|exit|terminal|seat)\s+$", g[:m.start()], re.I):
            continue
        if re.match(r"\s*(?:NIS|km|kg|cm|mm|ml|mg|GB|MB|TB|KB|C\b|F\b|V\b|W\b|A\b|m\b|m2\b|x\b|inch\b|kW|mAh)", g[m.end():]):
            continue
        sc = m.group(2)
        yield m.start(), m.end(), words(iv) + (f" {sc}" if sc else ""), "number"
    for m in re.finditer(r"(?<![\w-])(two|three|four|five|six|seven|eight|nine)(?= [a-z]+s\b)", g, re.I):
        if m.start() == 0 or g[m.start() - 2:m.start()] in (". ", "? ", "! "):
            continue
        yield m.start(), m.end(), str(SMALL.index(m.group(1).lower()) + 2), "number"
    for m in re.finditer(r"\b(\d+(?:\.\d+)?)B\b", g):
        n = m.group(1)
        opts = [f"{n} B"]
        if n.isdigit() and 2 <= int(n) <= 9:
            opts.append(f"{ONES[int(n)]} B")
        if re.match(r" (?:model|parameters|instruct|base|chat)\b", g[m.end():]):
            opts.append(f"{n}b")
        yield m.start(), m.end(), rnd.choice(opts), "model-size"
    # --- units ------------------------------------------------------------------------------------------------------
    unit_words = {"km": ["kilometres", "kilometers"], "kg": ["kilograms", "kilos"], "cm": ["centimetres", "centimeters"],
                  "mm": ["millimetres", "millimeters"], "ml": ["millilitres", "milliliters"], "mg": ["milligrams"],
                  "GB": ["gigabytes"], "MB": ["megabytes"], "TB": ["terabytes"], "KB": ["kilobytes"],
                  "m": ["metres", "meters"], "m2": ["square metres", "square meters", "sqm"], "km2": ["square kilometres"]}
    for m in re.finditer(r"(?<![\w.,])(\d[\d,]*(?:\.\d+)?) (km/h|km2|m2|km|kg|cm|mm|ml|mg|GB|MB|TB|KB|m)\b(?!/)", g):
        n, u = m.group(1), m.group(2)
        if u == "km/h":
            opts = [f"{n} kilometres per hour", f"{n} km per hour", f"{n} kilometers per hour"]
        else:
            opts = [f"{n} {w}" for w in unit_words[u]]
            if u not in ("m", "m2", "km2"):
                opts.append(f"{n}{u}")
        yield m.start(), m.end(), rnd.choice(opts), "unit"
    # electrical units are joined to the number (UNIT-006, 2026-12-09): 750V, 65W, 2.5kW, 5,000mAh
    elec = {"V": ["volts", "V"], "A": ["amps"], "W": ["watts", "W"], "kW": ["kilowatts", "kW"], "kWh": ["kilowatt hours", "kWh"],
            "mAh": ["milliamp hours", "mAh"], "mA": ["milliamps"], "kV": ["kilovolts", "kV"]}
    for m in re.finditer(r"(?<![\w.,])(\d[\d,]*(?:\.\d+)?)(kWh|kW|mAh|mA|kV|V|A|W)\b", g):
        n, u = m.group(1), m.group(2)
        opts = [f"{n} {w}" for w in elec[u]]
        if u in ("V", "W") and re.match(r" [a-z]", g[m.end():]):
            opts.append(f"{n}-{ {'V': 'volt', 'W': 'watt'}[u] }")
        yield m.start(), m.end(), rnd.choice(opts), "unit"
    for m in re.finditer(r"(?<![\w.,])(-?\d+(?:\.\d+)?)([CF])\b", g):
        sc = {"C": "Celsius", "F": "Fahrenheit"}[m.group(2)]
        opts = [f"{m.group(1)} degrees {sc}", f"{m.group(1)}°{m.group(2)}", f"{m.group(1)} {m.group(2)}"]
        yield m.start(), m.end(), rnd.choice(opts), "unit"
    for m in re.finditer(r"\b(\d+(?:\.\d+)?) x (\d+(?:\.\d+)?) (cm|mm|m)\b", g):
        a, b_, u = m.groups()
        opts = [f"{a} by {b_} {u}", f"{a}x{b_} {u}", f"{a} {u} by {b_} {u}"]
        if u == "cm":
            opts.append(f"{a} by {b_} centimetres")
        yield m.start(), m.end(), rnd.choice(opts), "unit"
    for m in re.finditer(r"\b(\d+) inch\b", g):
        yield m.start(), m.end(), f"{m.group(1)}-inch", "unit"
    # --- phone numbers ----------------------------------------------------------------------------------------------
    for m in re.finditer(r"\b(0\d{1,2})-(\d{3})-(\d{4})\b", g):
        yield m.start(), m.end(), rnd.choice(["".join(m.groups()), " ".join(m.groups())]), "phone"
    # --- characters -------------------------------------------------------------------------------------------------
    for m in re.finditer(r"(?<=\w)'(?=\w)", g):
        yield m.start(), m.end(), "’", "char"
    commas = list(re.finditer(r"(?<=\w), (?=\w)", g))
    if commas:
        m = rnd.choice(commas)
        yield m.start(), m.end(), rnd.choice([" — ", "—", " – ", "; ", " , ", ",, "]), "char"
    for m in re.finditer(r"(?<=[A-Z][a-z]) and (?=[A-Z])", g):
        yield m.start(), m.end(), " & ", "char"
    for m in re.finditer(r"\.\.\.", g):
        yield m.start(), m.end(), "…", "char"
    for m in re.finditer(r"\bC plus plus\b", g):
        yield m.start(), m.end(), "C++", "char"
    for w, a in (("cafe", "café"), ("resume", "résumé"), ("naive", "naïve"), ("cliche", "cliché"), ("fiance", "fiancé"),
                 ("Cafe", "Café"), ("decor", "décor"), ("Zurich", "Zürich"), ("Sao Paulo", "São Paulo")):
        for m in re.finditer(rf"\b{w}\b", g):
            yield m.start(), m.end(), a, "char"
    sp = [m for m in re.finditer(r" ", g)]
    if sp and rnd.random() < 0.3:
        m = rnd.choice(sp)
        yield m.start(), m.end(), "  ", "char"
    # --- lexicon (decisions and corrections Daniel applies everywhere) -----------------------------------------------
    for frm, to in LEX_REWRITES:
        for m in re.finditer(rf"(?<![\w'-]){re.escape(to)}(?![\w'-])", g):
            yield m.start(), m.end(), frm, "lexicon"
    for wrong, right in LEX_CORRECTIONS:
        for m in re.finditer(rf"(?<![\w'-]){re.escape(right)}(?![\w'-])", g, re.I):
            rep = wrong if not m.group(0)[0].isupper() else wrong[0].upper() + wrong[1:]
            yield m.start(), m.end(), rep, "lexicon"


def flag_cands(gold: str, rnd: random.Random, names_task: bool):
    """Flag-only lexicon drift (LEX-002 variants, LEX-003 casing): one span, verified by check() flagging it."""
    if names_task:
        return
    low = gold.lower()
    for term, variants in LEX_VARIANTS:
        if term.split()[0] not in low:
            continue
        for m in re.finditer(rf"(?<![\w'-]){re.escape(term)}(?![\w'-])", gold, re.I):
            v = rnd.choice(variants)
            src = m.group(0)
            if src[0].isupper():
                v = v[0].upper() + v[1:]
            if any(c.isupper() for c in src[1:]):
                v = " ".join(w.capitalize() for w in v.split())
            yield m.start(), m.end(), v, "lexicon-variant"
    for low_form, cased in LEX_CASED:
        if low_form.split()[0] not in low:
            continue
        for m in re.finditer(rf"(?<![\w'-]){re.escape(cased)}(?![\w'-])", gold):
            if m.start() == 0 or gold[m.start() - 2:m.start()] in (". ", "? ", "! "):
                continue
            yield m.start(), m.end(), low_form, "lexicon-casing"


def _load_lexicon():
    lx = ROOT / "lexicon"
    dec = json.loads((lx / "decisions.json").read_text())
    rewrites = [(r["from"], r["to"]) for r in dec["rewrites"] if r["from"] != r["to"]]
    corr = json.loads((lx / "manual-corrections.json").read_text())["corrections"]
    corrections = [(c["wrong"][0], c["right"]) for c in corr if c.get("apply_everywhere")]
    eng = set(json.loads((lx / "english-collisions.json").read_text())["words"])
    terms = json.loads((lx / "hebrew-terms.json").read_text())["terms"]
    variants = []
    for t in terms:
        vs = [v for v in t.get("variants", []) if v not in eng and v.lower() != t["term"].lower() and len(v) > 2]
        if vs and len(t["term"]) > 3:
            variants.append((t["term"], vs))
    cased = json.loads((lx / "hebrew-term-casing.json").read_text())["cased"]
    cased_pairs = [(k, v) for k, v in cased.items() if k != v and len(k) > 3]
    return rewrites, corrections, variants, cased_pairs


LEX_REWRITES, LEX_CORRECTIONS, LEX_VARIANTS, LEX_CASED = _load_lexicon()


def apply(gold: str, picks):
    out, pos = [], 0
    for s, e, rep, _ in sorted(picks):
        out.append(gold[pos:s])
        out.append(rep)
        pos = e
    out.append(gold[pos:])
    return "".join(out)


def pick(cs, rnd, k):
    """Pick up to k non-overlapping spans, choosing the family first (character drift weighted down, since nearly
    every text has a comma or an apostrophe) and then a span of it."""
    by = {}
    for c in cs:
        by.setdefault(c[3], []).append(c)
    chosen = []
    fams = list(by)
    while fams and len(chosen) < k:
        f = rnd.choices(fams, [0.25 if x == "char" else 1.0 for x in fams])[0]
        opts = [c for c in by[f] if all(c[1] <= o[0] or c[0] >= o[1] for o in chosen)]
        if opts:
            chosen.append(rnd.choice(opts))
        by[f] = [c for c in by[f] if c not in chosen]
        if not opts or not by[f] or rnd.random() < 0.5:
            fams.remove(f)
    return chosen
