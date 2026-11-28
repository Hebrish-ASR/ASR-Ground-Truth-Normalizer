"""LEX-*: decided forms, Hebrew romanization and casing, from lexicon/*.json. Terms match on word boundaries only."""
import re

from .engine import Edit, NO_SUGGESTION, load_json, sub_edits

_CACHE = {}


def _get(name, build):
    if name not in _CACHE:
        _CACHE[name] = build()
    return _CACHE[name]


def at_start(text, i):
    head = text[:i].rstrip()
    return not head or head[-1] in ".!?:"


def bounded(term):
    """A word-boundary pattern for a term (apostrophes and hyphens count as word characters)."""
    return re.compile(r"(?<![\w'’-])" + re.escape(term) + r"(?![\w'’-])")


# ---- LEX-001 decided forms ---------------------------------------------------------------------------------------------
def decisions():
    def build():
        d = load_json("lexicon/decisions.json")
        rx = [(re.compile(r"(?<![\w./@-])" + re.escape(r["from"]) + r"(?![\w-]|\.\w|/)"), r["to"], r["from"]) for r in d["rewrites"]]
        protect = re.compile("|".join([*map(re.escape, d.get("protect", [])), r"Yom Tov [A-Z]\w+"]))
        apart = {k["key"].lower() for k in d.get("keep_apart", [])}
        return rx, protect, apart
    return _get("decisions", build)


def p_decisions(text, ctx):
    rx, protect, _ = decisions()
    prot = [m.span() for m in protect.finditer(text)]
    ex = load_json("rules/exemptions.json")
    limited = (ctx or {}).get("task") in set(ex["task_groups"]["names_and_sources"])
    for r, to, frm in rx:
        if frm not in text:
            continue
        if limited and to not in ex["name_task_decisions"]:
            continue
        for m in r.finditer(text):
            if any(a <= m.start() and m.end() <= b for a, b in prot):
                continue
            rep = to[0].upper() + to[1:] if at_start(text, m.start()) else to
            if rep != m.group(0):
                yield Edit(m.start(), m.end(), rep)


# ---- LEX-002 Hebrew variant spellings (flag) ---------------------------------------------------------------------------
def variants():
    def build():
        terms = load_json("lexicon/hebrew-terms.json")["terms"]
        cased = load_json("lexicon/hebrew-term-casing.json")["cased"]
        coll = set(w.lower() for w in load_json("lexicon/english-collisions.json")["words"])
        pron = load_json("lexicon/pronunciation-variants.json")["groups"]
        deliberate = {f.lower() for g in pron for k in ("israeli", "ashkenazi") for f in g.get(k, [])}
        apart = decisions()[2]
        out = {}  # first word of the variant -> [(pattern, canonical)]
        for t in terms:
            for v in t.get("variants", []):
                lv = v.lower()
                if lv in coll or lv in deliberate or lv in apart or lv == t["term"].lower():
                    continue
                key = (WORD.match(lv) or re.match(r"\S+", lv)).group(0)
                out.setdefault(key, []).append(
                    (re.compile(r"(?<![\w'’-])" + re.escape(v) + r"(?![\w'’-])", re.I), cased.get(t["term"], t["term"])))
        return out
    return _get("variants", build)


WORD = re.compile(r"[\w'’-]+")


def p_variants(text, ctx):
    index = variants()
    pats = [pc for w in {w.lower() for w in WORD.findall(text)} & index.keys() for pc in index[w]]
    for rx, canon in pats:
        for m in rx.finditer(text):
            if m.group(0)[0].isupper() and canon[0].islower() and not at_start(text, m.start()):
                continue  # a lower-case term capitalised mid-sentence is part of a name (Lehi, Elon Moreh): never respelled
            rep = canon[0].upper() + canon[1:] if m.group(0)[0].isupper() and canon[0].islower() else canon
            yield Edit(m.start(), m.end(), rep)


# ---- LEX-003 Hebrew term casing (flag) ---------------------------------------------------------------------------------
def casing():
    def build():
        c = load_json("lexicon/hebrew-term-casing.json")["cased"]
        apart = decisions()[2]
        keep_lower = set(load_json("lexicon/english-collisions.json").get("keep_lower", []))
        return [(re.compile(r"(?<![\w'’-])" + re.escape(k) + r"(?![\w'’-])", re.I), v, k) for k, v in
                sorted(c.items(), key=lambda kv: -len(kv[0])) if k not in apart and k not in keep_lower]
    return _get("casing", build)


def p_casing(text, ctx):
    seen = []
    low = text.lower()
    for rx, cased, key in casing():
        if key not in low:
            continue
        for m in rx.finditer(text):
            if any(a <= m.start() and m.end() <= b for a, b in seen):
                continue  # inside a longer cased term
            seen.append(m.span())
            s = m.group(0)
            want = cased
            if at_start(text, m.start()):
                want = cased[0].upper() + cased[1:]
                if s == want or s[0].isupper() and s[1:] == cased[1:]:
                    continue
            if s != want:
                yield Edit(m.start(), m.end(), want)


# ---- LEX-004 / LEX-005 manual corrections ---------------------------------------------------------------------------------
def corrections(everywhere):
    def build():
        out = []
        for c in load_json("lexicon/manual-corrections.json")["corrections"]:
            if c["apply_everywhere"] != everywhere or "/" in c["right"]:
                continue
            for w in c["wrong"]:
                if w.lower() == c["right"].lower():
                    continue  # casing only: LEX-001 has it
                out.append((re.compile(r"(?<![\w'’-])" + re.escape(w) + r"(?![\w'’-])", re.I), c["right"], w.lower()))
        return out
    return _get(f"corr{everywhere}", build)


def _corr(everywhere):
    def p(text, ctx):
        low = text.lower()
        for rx, right, w in corrections(everywhere):
            if w not in low:
                continue
            for m in rx.finditer(text):
                rep = right[0].upper() + right[1:] if m.group(0)[0].isupper() else right
                yield Edit(m.start(), m.end(), rep)
    return p


# ---- LEX-006 joined "ha" prefix capitalised inside a word (flag) ------------------------------------------------------
def p_ha_prefix(text, ctx):
    if "Ha" not in text:
        return ()
    allowed = _get("ha_allowed", lambda: {w for r in load_json("lexicon/decisions.json")["rewrites"] for w in r["to"].split()} | {"HaOref"})

    def f(m, t):
        w = m.group(0)
        if w in allowed:
            return False
        return w[:2] + w[2:].lower()
    return sub_edits(re.compile(r"\bHa[A-Z][a-z]{2,}\b"), f, text)


PASSES = {"LEX-001": [p_decisions], "LEX-002": [p_variants], "LEX-003": [p_casing], "LEX-004": [_corr(True)],
          "LEX-005": [_corr(False)], "LEX-006": [p_ha_prefix]}
