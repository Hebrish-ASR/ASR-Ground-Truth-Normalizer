#!/usr/bin/env python3
"""Build the training pairs for a small text-to-text ground-truth normaliser (2026-12-09). See model/README.md.

  python3 model/build_pairs.py build [--workers 4] [--limit N]    # all splits, pilot and stats (stdlib only, ~15 min)
  cd ../ASR-Training && with-secrets python3 ../ASR-Ground-Truth-Normalizer/model/build_pairs.py context   # LLM context cases (paid)
  python3 model/build_pairs.py validate-context                    # re-filter the raw LLM items (free)

Inputs (read-only) from the ASR-Training checkout (env ASR_TRAINING, default ~/repos/github/audio-dictation/ASR-Training):
data/bank.json, recorder/data/task-prompts/*.json, data/stories/*/ch*.md, data/ai-books/*/normalize-2026-12-09*.json.
gtnorm (this checkout) is the oracle for every pair.

Output rows (model/data/{train,validation,test,pilot}.jsonl):
  {"input", "target", "kind", "source", "task", "verified"}
verified: "fix" = gtnorm.fix(input) == target; "flag" = gtnorm.check(input) flags the drifted span with the target's
form as its suggestion (flag-only lexicon rules); "identity" = input == target and target passes check;
"page-rewrite" = a real 2026-12-09 book-page rewrite whose target passes check but which gtnorm.fix does not reproduce
(the money repair); "llm" = an LLM-labelled context case whose target passes check (rules can only flag these).
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import random
import re
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import gtnorm  # noqa: E402
from gtnorm.engine import load_json  # noqa: E402
import drift  # noqa: E402

ASR = Path(os.environ.get("ASR_TRAINING", Path.home() / "repos/github/audio-dictation/ASR-Training"))
DATA = HERE / "data"
SEED = 20261209
MAX_IN = 600      # characters, input and target
CHUNK = 520       # gold chunks leave room for drift that lengthens the text
TRAIN_CAP = 200_000
EVAL_CAP = 8_000  # per eval split, before the real page rewrites and the context cases (all kept)
DRIFT_KIND_CAP = 24_000  # per drift kind in train, so apostrophes do not swamp currency
IDENTITY_SHARE = 0.40
OK_FLAGS = {"STY-002", "STY-003"}  # flags a gold may still carry (lower-case product names, unterminated)

EX = load_json("rules/exemptions.json")
GROUPS = {k: set(v) for k, v in EX["task_groups"].items()}
EXEMPT_TASKS = GROUPS["quoted_or_worded"] | GROUPS["verified_texts"] | GROUPS["translated_texts"] | {"currency"}
NOT_TEXT = GROUPS["not_text"]
NAMES = GROUPS["names_and_sources"]
# gtnorm's TIME-001 rewrites a sentence-final "p.m." before the next sentence as "PM" and loses the stop
# ("at 2 p.m. Knesset Speaker ..." -> "at 2 PM Knesset Speaker ..."), seen 2026-12-09; such texts are kept out.
PM_SWALLOW = re.compile(r"\b(?:AM|PM) (?!Israel|Eastern|Pacific|Central|Mountain|ET\b|EST\b|PST\b|GMT\b|UTC\b|IST\b|Irish|London|New York|Jerusalem|Tel Aviv)[A-Z][a-z]")
PM_DOTTED_MID = re.compile(r"\b[ap]\.m\. [A-Z]", re.I)
TRICKY = re.compile(
    r"\b(?:hundreds|thousands|millions|dozens) of\b|\bone in a (?:million|thousand)\b|\bthanks a million\b|"
    r"\btwenty-four seven\b|\bnine to five\b|\bten out of ten\b|\bcloud nine\b|\beleventh hour\b|\bhundred percent\b|"
    r"\bpounds? of\b|(?<=\w )(?:One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|Eleven|Twelve|Twenty|Forty|Fifty|Hundred)\b|"
    r"ElevenLabs|\bSection \d+ [A-Z]\b|\b(?:a|one) (?:hundred|thousand|million)\b|\b(?:two|three|four|five|six|seven|eight|nine) (?!\w+s\b)\w+")
TRICKY_HAND = [  # identity rows written for the exemptions the data has few of (2026-12-09); no auto-fix violation (UNIT-005, CUR-004 flags are the point)
    "Twenty One Pilots played in Tel Aviv last night.", "ElevenLabs released a new voice model.",
    "I need 5 pounds of flour for the challah.", "See Section 10 A of the contract.", "Catch-22 is my favourite book.",
    "I am a hundred percent sure about it.", "Thanks a million for the help.", "She works nine to five at the bank.",
    "The Three Musketeers is on tonight.", "He scored ten out of ten on the test.", "We sold hundreds of copies.",
    "It was the eleventh hour before we shipped it.", "My grandmother was born in the forties.",
    "I read Nineteen Eighty-Four at school.", "One Direction played in Dublin.", "Maroon Five is touring again.",
    "Ocean's Eleven is on Netflix.", "It is twenty-four seven at the hospital.", "She was on cloud nine after the call.",
    "He paid a few thousand for the car.", "Use the Pixel 9 Pro for testing.", "Daniel ran Llama 3 on the server.",
    "The Big Four accounting firms are hiring.", "Studio 54 was a famous club.", "Seven Up is a soft drink.",
    "The Jackson Five were a family band.", "Turn the image 90 degrees to the left.", "The baby weighs 8 pounds.",
    "A 4K TV is on sale this week.", "We trained a 1.7B model and a 135M model.", "Cut the three loaves in half.",
    "Chapter Eleven bankruptcy is a legal process.", "He ran a 5K race on Friday morning.",
]


def h(s: str) -> int:
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16)


def chunks(text: str, limit=CHUNK):
    """Split at sentence ends into pieces of at most `limit` characters; a sentence longer than that is dropped."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return [text] if text else []
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text)
    out, cur = [], ""
    for s in sents:
        if len(s) > limit:
            if cur:
                out.append(cur)
            cur = ""
            continue
        if cur and len(cur) + 1 + len(s) > limit:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


# ---- sources ---------------------------------------------------------------------------------------------------------
def gold_sources():
    """Yield (text, task, doc, source) for every candidate gold text."""
    bank = json.loads((ASR / "data/bank.json").read_text())
    for p in bank["prompts"]:
        for c in chunks(p["text"]):
            yield c, None, f"bank:{p['id']}", f"bank:{p['id']}"
    for f in sorted(glob.glob(str(ASR / "recorder/data/task-prompts/*.json"))):
        task = Path(f).stem
        doc = json.loads(Path(f).read_text())
        rows = doc["prompts"] if isinstance(doc, dict) else doc
        for i, r in enumerate(rows):
            texts = [r] if isinstance(r, str) else ([r["target"]] if r.get("target") else [r["text"]] if r.get("text") else
                                                    list(r.get("paragraphs") or []))
            for j, t in enumerate(texts):
                if not isinstance(t, str):
                    continue
                for k, c in enumerate(chunks(t)):
                    yield c, task, f"task:{task}:{i}", f"task:{task}#{i}" + (f".{j}" if len(texts) > 1 else "") + (f".c{k}" if k else "")
    for f in sorted(glob.glob(str(ASR / "data/stories/*/ch*.md"))):
        slug, ch = Path(f).parent.name, Path(f).stem
        for line in Path(f).read_text().splitlines():
            m = re.match(r"^(\d+)\. (.+)$", line)
            if m:
                for k, c in enumerate(chunks(m.group(2))):
                    yield c, None, f"book:{slug}", f"story:{slug}/{ch}#{m.group(1)}" + (f".c{k}" if k else "")


def page_rewrites():
    """Real drift: today's page rewrites in data/ai-books/*/normalize-2026-12-09*.json (old -> new)."""
    for f in sorted(glob.glob(str(ASR / "data/ai-books/*/normalize-2026-12-09*.json"))):
        d = json.loads(Path(f).read_text())
        slug, tag = Path(f).parent.name, Path(f).stem.replace("normalize-", "")
        for p in d.get("pages", []):
            old, new = p["old"], p["new"]
            a, b = chunks(old, MAX_IN), chunks(new, MAX_IN)
            if len(a) != len(b):
                continue
            for k, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    yield x, y, f"book:{slug}", f"ai-book:{slug}/{p['chapter']}#{p['page']}:{tag}" + (f".c{k}" if k else "")


# ---- per-gold work (runs in worker processes) -------------------------------------------------------------------------
def ctx_of(task):
    return {"task": task} if task else {}


def bad_flags(vs):
    return [v for v in vs if not v.autofix and v.rule not in OK_FLAGS]


def process(item):
    """Return (gold_or_None, rows, failures) for one candidate gold text."""
    text, task, doc, source = item
    ctx = ctx_of(task)
    rnd = random.Random(h(source) ^ SEED)
    rows, fails = [], collections.Counter()
    if PM_SWALLOW.search(text) or PM_DOTTED_MID.search(text) or len(text) > MAX_IN:
        return None, rows, {"skip:pm-or-long": 1}
    vs = gtnorm.check(text, ctx)
    gold = text
    if any(v.autofix for v in vs):
        fixed, fired = gtnorm.fix(text, ctx)
        vs2 = gtnorm.check(fixed, ctx)
        if any(v.autofix for v in vs2) or bad_flags(vs2) or fixed == text or PM_SWALLOW.search(fixed):
            return None, rows, {"skip:gold-not-fixable": 1}
        rows.append({"input": text, "target": fixed, "kind": "real:gtnorm-fix", "source": source, "task": task,
                     "verified": "fix", "doc": doc, "rules": fired})
        gold, vs = fixed, vs2
    if bad_flags(vs):
        return None, rows, {"skip:gold-flagged": 1}
    if task in NOT_TEXT:
        return gold, rows, fails  # symbols and addresses: identity only
    # auto-fix drift, 1 or 2 inputs per gold
    cs = list(drift.cands(gold, rnd))
    made = set()
    for attempt in range(2 if len(cs) > 1 else 1):
        if not cs:
            break
        k = rnd.choices([1, 2, 3], [0.55, 0.3, 0.15])[0]
        picks = drift.pick(list(cs), rnd, k)
        inp = drift.apply(gold, picks)
        fams = sorted({p[3] for p in picks})
        if inp == gold or inp in made or len(inp) > MAX_IN:
            continue
        made.add(inp)
        if gtnorm.fix(inp, ctx)[0] == gold:
            rows.append({"input": inp, "target": gold, "kind": "drift:" + (fams[0] if len(fams) == 1 else "mixed"),
                         "source": source, "task": task, "verified": "fix", "doc": doc})
        else:
            for f in fams:
                fails[f"unverified:{f}" + ("" if len(picks) == 1 else ":multi")] += 1
            if len(picks) == 1:
                fails[f"example:{fams[0]}"] = f"{inp} -> {gtnorm.fix(inp, ctx)[0]} (gold: {gold})"
    # flag-only lexicon drift (one span)
    fc = list(drift.flag_cands(gold, rnd, task in NAMES))
    if fc and rnd.random() < 0.6:
        s, e, rep, fam = rnd.choice(fc)
        inp = gold[:s] + rep + gold[e:]
        want = gold[s:e]
        hit = [v for v in gtnorm.check(inp, ctx) if v.span == (s, s + len(rep)) and v.suggestion and v.suggestion.lower() == want.lower()]
        if hit and len(inp) <= MAX_IN and gtnorm.fix(inp, ctx)[0] == inp:
            rows.append({"input": inp, "target": gold, "kind": "drift:" + fam, "source": source, "task": task,
                         "verified": "flag", "doc": doc})
        else:
            fails[f"unverified:{fam}"] += 1
    return gold, rows, fails


def identity_kind(gold, task):
    if task in EXEMPT_TASKS or task in NOT_TEXT:
        return "identity:exempt"
    if TRICKY.search(gold):
        return "identity:tricky"
    return "identity"


# ---- assembly ---------------------------------------------------------------------------------------------------------
def split_of(doc: str, real_docs: set) -> str:
    x = h(doc) % 1000
    if doc in real_docs:       # books with a real page rewrite: most go to the eval splits
        return "validation" if x < 350 else "test" if x < 700 else "train"
    if doc.startswith("llm:"):
        return "validation" if x < 100 else "test" if x < 200 else "train"
    return "validation" if x < 30 else "test" if x < 60 else "train"


def build(args):
    rnd = random.Random(SEED)
    items, seen = [], set()
    for it in gold_sources():
        if it[0] not in seen:
            seen.add(it[0])
            items.append(it)
    if args.limit:
        rnd.shuffle(items)
        items = items[:args.limit]
    print(f"{len(items)} unique candidate golds", flush=True)
    golds, rows, fails = [], [], collections.Counter()
    examples = {}
    with Pool(args.workers) as pool:
        for n, (gold, rs, fl) in enumerate(pool.imap(process, items, chunksize=200)):
            if gold is not None:
                it = items[n]
                golds.append({"input": gold, "target": gold, "kind": identity_kind(gold, it[1]), "source": it[3], "task": it[1],
                              "verified": "identity", "doc": it[2]})
            rows.extend(rs)
            for k, v in fl.items():
                if k.startswith("example:"):
                    examples.setdefault(k[8:], []).append(v) if len(examples.get(k[8:], [])) < 5 else None
                else:
                    fails[k] += v
            if n % 20000 == 0:
                print(f"  {n}/{len(items)}", flush=True)
    for t in TRICKY_HAND:
        assert not any(v.autofix for v in gtnorm.check(t)), t  # flags allowed: these rows are the deliberate keeps
        golds.append({"input": t, "target": t, "kind": "identity:tricky", "source": "hand:2026-12-09", "task": None,
                      "verified": "identity", "doc": "hand:" + t})
    # real page rewrites
    real, real_docs = [], set()
    for x, y, doc, source in page_rewrites():
        if PM_SWALLOW.search(y) or PM_DOTTED_MID.search(x):
            fails["skip:page-rewrite-pm"] += 1
            continue
        vs = gtnorm.check(y)
        if any(v.autofix for v in vs):
            fails["skip:page-rewrite-target-not-conforming"] += 1
            continue
        ver = "fix" if gtnorm.fix(x)[0] == y else "page-rewrite"
        real.append({"input": x, "target": y, "kind": "real:page-rewrite", "source": source, "task": None, "verified": ver, "doc": doc})
        real_docs.add(doc)
    # context cases
    ctxrows = []
    p = DATA / "sources/context_llm.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            kind = f"context:{r['case']}" + ("" if r["input"] != r["target"] else ":keep")
            ctxrows.append({"input": r["input"], "target": r["target"], "kind": kind, "source": f"llm:{r['call']}#{r['raw_line']}",
                            "task": None, "verified": "llm", "doc": f"llm:{r['call']}#{r['raw_line']}"})
    allrows = rows + real + ctxrows + golds
    # dedupe on (input, target); keep the first (real and drift before identity)
    out, seen_pairs = [], set()
    for r in allrows:
        key = (r["input"], r["target"])
        if key in seen_pairs or len(r["input"]) > MAX_IN or len(r["target"]) > MAX_IN:
            continue
        seen_pairs.add(key)
        r["split"] = split_of(r["doc"], real_docs)
        out.append(r)
    # no target text in two splits (the same sentence can come from two documents)
    first = {}
    for r in sorted(out, key=lambda r: {"train": 0, "validation": 1, "test": 2}[r["split"]]):
        first.setdefault(r["target"], r["split"])
    leak = sum(1 for r in out if first[r["target"]] != r["split"])
    out = [r for r in out if first[r["target"]] == r["split"]]
    print(f"dropped {leak} rows whose target is also in an earlier split", flush=True)
    by = collections.defaultdict(list)
    for r in out:
        by[r["split"]].append(r)
    final = {s: compose(by[s], s, random.Random(SEED + i)) for i, s in enumerate(("train", "validation", "test"))}
    DATA.mkdir(exist_ok=True)
    for s, rs in final.items():
        write(DATA / f"{s}.jsonl", rs)
    pilot = stratified(final["train"], 5000, random.Random(SEED + 9))
    write(DATA / "pilot.jsonl", pilot)
    stats = {
        "built": "2026-12-09", "gtnorm_commit": os.popen(f"git -C {HERE.parent} rev-parse --short HEAD").read().strip(),
        "gtnorm_uncommitted": os.popen(f"git -C {HERE.parent} status --porcelain -- gtnorm rules lexicon").read().split("\n")[:-1],
        "asr_training_commit": os.popen(f"git -C {ASR} rev-parse --short HEAD").read().strip(),
        "unique_candidate_golds": len(items), "usable_golds": len(golds),
        "splits": {s: {"rows": len(rs), "kinds": dict(sorted(collections.Counter(r["kind"] for r in rs).items())),
                       "verified": dict(collections.Counter(r["verified"] for r in rs))} for s, rs in final.items()},
        "pilot": {"rows": len(pilot), "kinds": dict(sorted(collections.Counter(r["kind"] for r in pilot).items()))},
        "identity_share": {s: round(sum(r["kind"].startswith("identity") or r["kind"].endswith(":keep") for r in rs) / max(1, len(rs)), 3)
                           for s, rs in final.items()},
        "skipped_and_unverified": dict(sorted(fails.items())),
        "unverified_examples": examples,
        "cross_split_target_leaks_dropped": leak,
    }
    (DATA / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({s: v["rows"] for s, v in stats["splits"].items()}), flush=True)


def compose(rs, split, rnd):
    """Cap a split: keep every real and context row, cap each drift kind, then fill identity to IDENTITY_SHARE."""
    keep = [r for r in rs if r["kind"].startswith(("real:", "context:"))]
    drift_rows = collections.defaultdict(list)
    ident = collections.defaultdict(list)
    for r in rs:
        if r["kind"].startswith("drift:"):
            drift_rows[r["kind"]].append(r)
        elif r["kind"].startswith("identity"):
            ident[r["kind"]].append(r)
    cap_total = TRAIN_CAP if split == "train" else EVAL_CAP
    kind_cap = DRIFT_KIND_CAP if split == "train" else max(300, EVAL_CAP // 12)
    for k, v in drift_rows.items():
        rnd.shuffle(v)
        keep += v[:kind_cap]
    # changed rows are at most (1 - IDENTITY_SHARE) of the split
    changed_cap = int(cap_total * (1 - IDENTITY_SHARE))
    if len(keep) > changed_cap:
        fixed = [r for r in keep if r["kind"].startswith(("real:", "context:"))]
        rest = [r for r in keep if not r["kind"].startswith(("real:", "context:"))]
        rnd.shuffle(rest)
        keep = fixed + rest[:max(0, changed_cap - len(fixed))]
    n_ident = min(cap_total - len(keep), int(len(keep) * IDENTITY_SHARE / (1 - IDENTITY_SHARE)))
    # identity: every hand row, exempt and tricky up to half the identity budget, then ordinary
    pool = []
    for k in ("identity:tricky", "identity:exempt"):
        v = ident.get(k, [])
        rnd.shuffle(v)
        pool += [r for r in v if r["source"].startswith("hand:")] + [r for r in v if not r["source"].startswith("hand:")][:n_ident // 4]
    v = ident.get("identity", [])
    rnd.shuffle(v)
    pool += v[:max(0, n_ident - len(pool))]
    out = keep + pool[:n_ident]
    rnd.shuffle(out)
    return out


def stratified(rs, n, rnd):
    by = collections.defaultdict(list)
    for r in rs:
        by[r["kind"]].append(r)
    for v in by.values():
        rnd.shuffle(v)
    floor = min(100, n // (2 * len(by)))
    out = []
    for k, v in by.items():
        out += v[:floor]
    rest = [r for k, v in by.items() for r in v[floor:]]
    rnd.shuffle(rest)
    want = n - len(out)
    # proportional fill from the remainder
    out += rest[:want]
    rnd.shuffle(out)
    return out


def write(path, rs):
    with path.open("w") as f:
        for r in rs:
            f.write(json.dumps({k: r[k] for k in ("input", "target", "kind", "source", "task", "verified")}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "context", "validate-context"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="process only N random golds (a quick trial)")
    a = ap.parse_args()
    import context_cases as cc
    if a.cmd == "context":
        cc.generate()
        cc.validate()
    elif a.cmd == "validate-context":
        cc.validate()
    else:
        build(a)


if __name__ == "__main__":
    main()
