#!/usr/bin/env python3
"""Read-only sweep of the training repo's reading texts with gtnorm check; writes one JSON report.

  python3 scripts/library_report.py --root ~/repos/github/audio-dictation/ASR-Training \
      --out reports/2026-11-28-library.json [--no-prompts]

Corpora:
  library       data/stories/*/ch*.md, every numbered screen ("N. text"), no task exemptions (books are prose)
  task_prompts  recorder/data/task-prompts/*.json, the ground truth of each row (`target`, else `text`), task = file stem,
                so rules/exemptions.json applies. Only span text and file:row locations are reported for prompts, never
                the whole sentence.
Nothing in --root is written. The report holds: counts per rule and corpus, the 20 most common violations, the
"3B vs three B" style conflicts (one quantity written several ways) with examples, and the evidence counts for
rules/open-decisions.json.
"""
import argparse
import collections
import datetime
import glob
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gtnorm import __version__, check  # noqa: E402
from gtnorm.engine import load_json  # noqa: E402

STORY_LINE = re.compile(r"^(\d+)\. (.*)$")

# One quantity, several written forms. Each form: label -> regex. Counted over every corpus with up to 5 examples each.
CONFLICTS = {
    "model_sizes": {"note": "a model or parameter size ('3B vs three B')",
                    "forms": {"3B (digits+B)": r"\b\d+(?:\.\d+)?B\b", "3 B (spaced)": r"\b\d+(?:\.\d+)? B\b(?! ?[a-z])",
                              "three B (words)": r"(?i)\b(?:one|two|three|four|five|six|seven|eight|nine|ten|seventy)[ -](?-i:B)\b",
                              "3 billion parameters (digits)": r"\b\d+(?:\.\d+)? billion[ -]param",
                              "three billion parameters (words)": r"(?i)\b(?:one|two|three|four|five|six|seven|eight|nine)[ -]billion[ -]param",
                              "3b (lower case)": r"\b\d+(?:\.\d+)?b\b(?=[ -](?:model|param|instruct|base))"}},
    "percent": {"note": "a percentage", "forms": {"40%": r"\d%", "40 percent": r"(?i)\d (?:percent|per cent)\b",
                                                   "forty percent (words)": r"(?i)\b(?:ten|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|one|two|three|four|five|six|seven|eight|nine)[ -](?:percent|per cent)\b"}},
    "shekels": {"note": "a shekel amount", "forms": {"50 NIS": r"\d NIS\b", "50 shekels": r"(?i)\d shekels?\b(?! (?:notes?|coins?|bills?))",
                                                     "NIS 50 / ILS / ₪": r"\bNIS \d|\d ?ILS\b|₪"}},
    "thousands_in_k": {"note": "a thousand count ('16k' vs '16,000')", "forms": {"16k": r"(?<![\w.$€£])\d[\d.,]*k\b", "16,000": r"\b\d{1,3},000\b"}},
    "am_pm": {"note": "a clock time with AM/PM", "forms": {"7 PM": r"\d [AP]M\b", "7PM": r"\d[AaPp][Mm]\b", "7 pm / 7 p.m.": r"\d ?[ap]\.m\.|\d [ap]m\b|\d ?[AP]\.M\."}},
    "kilometres": {"note": "a distance", "forms": {"5 km": r"\d km\b", "5 kilometres/kilometers": r"(?i)\d (?:kilomet(?:re|er)s?)\b"}},
    "temperature": {"note": "a temperature", "forms": {"27C": r"\b-?\d+(?:\.\d+)?[CF]\b", "27 degrees": r"(?i)\b-?\d+ degrees?\b(?! (?:of|celsius|fahrenheit))",
                                                         "27 degrees Celsius": r"(?i)\d degrees? (?:celsius|fahrenheit|centigrade)\b"}},
    "dollars": {"note": "a dollar amount", "forms": {"$20": r"\$\d", "20 dollars": r"(?i)\d dollars?\b(?! bills?)",
                                                      "twenty dollars (words)": r"(?i)\b(?:ten|twenty|thirty|forty|fifty|hundred|thousand|million|one|two|three|four|five|six|seven|eight|nine) dollars\b"}},
}


def screens(root):
    for f in sorted(glob.glob(str(root / "data/stories/*/ch*.md"))):
        rel = str(Path(f).relative_to(root))
        for i, line in enumerate(Path(f).read_text(encoding="utf-8").split("\n"), 1):
            m = STORY_LINE.match(line)
            if m:
                yield rel, i, m.group(2), {}


def prompts(root):
    for f in sorted(glob.glob(str(root / "recorder/data/task-prompts/*.json"))):
        rel = str(Path(f).relative_to(root))
        doc = json.loads(Path(f).read_text(encoding="utf-8"))
        rows = doc["prompts"] if isinstance(doc, dict) and "prompts" in doc else doc
        if not isinstance(rows, list):
            continue
        for i, r in enumerate(rows):
            if not isinstance(r, dict) or r.get("prompt") or r.get("paragraphs"):
                continue
            t = r.get("target") if isinstance(r.get("target"), str) and r["target"].strip() else r.get("text")
            if isinstance(t, str) and t.strip():
                yield rel, i, t, {"task": Path(f).stem, "kind": r.get("kind"), "source": r.get("source")}


def evidence_counts(patterns, texts, lexicon_terms, unsure):
    out = {}
    for label, rx in patterns.items():
        if rx.startswith("LEXICON:"):
            out[label] = sum(1 for t in lexicon_terms if rx.split(":", 1)[1] in t)
        elif rx == "UNSURE":
            pat = re.compile(r"(?i)(?<![\w'-])(?:" + "|".join(map(re.escape, unsure)) + r")(?![\w'-])")
            out[label] = sum(len(pat.findall(t)) for t in texts)
        else:
            c = re.compile(rx, re.M)
            out[label] = sum(len(c.findall(t)) for t in texts)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--no-prompts", action="store_true")
    a = ap.parse_args()
    root = a.root.expanduser().resolve()
    t0 = time.time()
    corpora = {"library": list(screens(root))}
    if not a.no_prompts:
        corpora["task_prompts"] = list(prompts(root))

    by_rule = {c: collections.Counter() for c in corpora}
    by_series = collections.defaultdict(collections.Counter)
    common = collections.Counter()
    common_where = collections.defaultdict(list)
    texts_with = {c: 0 for c in corpora}
    for cname, rows in corpora.items():
        for n, (rel, loc, text, ctx) in enumerate(rows):
            vs = check(text, ctx)
            if vs:
                texts_with[cname] += 1
            for v in vs:
                by_rule[cname][v.rule] += 1
                if cname == "library":
                    by_series[rel.split("/")[2]][v.rule] += 1
                key = (v.rule, v.text, v.suggestion)
                common[key] += 1
                if len(common_where[key]) < 3:
                    common_where[key].append(f"{rel}:{loc}" + (f" | {text[:160]}" if cname == "library" else ""))
            if n and n % 20000 == 0:
                print(f"{cname}: {n}/{len(rows)} in {time.time() - t0:.0f}s", file=sys.stderr, flush=True)

    meta_by_id = {r["id"]: r for f in sorted((Path(__file__).resolve().parent.parent / "rules").glob("[0-9][0-9]-*.json"))
                  for r in json.loads(f.read_text())["rules"]}
    top = [{"rule": r, "title": meta_by_id[r]["title"], "text": t, "suggestion": s, "count": c, "examples": common_where[(r, t, s)]}
           for (r, t, s), c in common.most_common(20)]

    conflicts = {}
    for name, spec in CONFLICTS.items():
        forms = {}
        for label, rx in spec["forms"].items():
            c = re.compile(rx)
            per, ex = {}, []
            for cname, rows in corpora.items():
                k = 0
                for rel, loc, text, _ in rows:
                    hits = c.findall(text)
                    if hits:
                        k += len(hits)
                        if len(ex) < 5 and (cname == "library" or len(ex) < 3):
                            m = c.search(text)
                            ex.append(f"{rel}:{loc} | " + (text[max(0, m.start() - 60):m.end() + 60] if cname == "library" else m.group(0)))
                per[cname] = k
            forms[label] = {"counts": per, "examples": ex}
        conflicts[name] = {"note": spec["note"], "forms": forms,
                           "conflict": sum(1 for f in forms.values() if sum(f["counts"].values())) > 1}

    lex = [t["term"] for t in load_json("lexicon/hebrew-terms.json")["terms"]]
    unsure = [u["term"] for u in load_json("lexicon/hebrew-term-casing.json")["unsure"]]
    od = load_json("rules/open-decisions.json")["decisions"]
    evidence = {d["id"]: {c: evidence_counts(d["evidence"], [r[2] for r in rows], lex, unsure) for c, rows in corpora.items()} for d in od}

    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    report = {
        "generated": datetime.date.today().isoformat(),
        "gtnorm_version": __version__,
        "source": {"repo": "ASR-Training (private)", "commit": commit, "read_only": True,
                   "library_glob": "data/stories/*/ch*.md", "prompts_glob": None if a.no_prompts else "recorder/data/task-prompts/*.json"},
        "texts": {c: len(rows) for c, rows in corpora.items()},
        "texts_with_violations": texts_with,
        "counts_per_rule": {c: dict(v.most_common()) for c, v in by_rule.items()},
        "autofix_vs_flag": {c: {"autofix": sum(n for r, n in v.items() if meta_by_id[r]["autofix"]),
                                "flag": sum(n for r, n in v.items() if not meta_by_id[r]["autofix"])} for c, v in by_rule.items()},
        "library_by_series": {s: dict(c.most_common()) for s, c in sorted(by_series.items())},
        "top_violations": top,
        "conflicts": conflicts,
        "open_decision_evidence": evidence,
        "notes": [
            "CHR-005 (double quotes) dominates the Library: dialogue and quoted terms in the source screens. The capture app shows them and publishes them only in text_full; the publisher's to_vocab drops them from text. So these are expected in screen text and are not errors in published targets.",
            "DATE-002 counts British day-month dates (19 February 2020) in book text; the rule is flag-only until Daniel confirms month-first as a general rule.",
            "The Library was read from the working tree at run time, which may include chapters not yet committed.",
        ],
        "seconds": round(time.time() - t0, 1),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"out": str(a.out), "texts": report["texts"], "seconds": report["seconds"]}))


if __name__ == "__main__":
    main()
