#!/usr/bin/env python3
"""Copy the publishable lexicon files from a checkout of the private training repo into lexicon/.

Usage:
  python3 scripts/sync_lexicon.py --source ~/repos/github/audio-dictation/ASR-Training

What is copied, and what is filtered (the training repo is private; this repo is public):
  data/hebrew-terms.json            -> lexicon/hebrew-terms.json        (term, category, variants only; source path dropped)
  data/hebrew-term-casing.json      -> lexicon/hebrew-term-casing.json  (cased, unsure; as is)
  data/pronunciation-variants.json  -> lexicon/pronunciation-variants.json (id, kind, he, meaning, israeli, ashkenazi)
  data/transcript-decisions.json    -> lexicon/decisions.json           (rewrites from/to/date/why, keep_apart key/why/date, protect)
  data/manual-vocab-corrections.json-> lexicon/manual-corrections.json  (date, wrong, right, meaning, audio_decides only;
                                                                         take ids, dataset names and file paths dropped)
Deliberately NOT copied: data/tech-terms.json (built from private configs and repo names), anything naming
buckets, datasets, take ids or infrastructure. Rerun after the source files change, then run the tests.
"""
import argparse, json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "lexicon"

# Corrections Daniel asked to apply everywhere (enforced as lexicon variants in the source); the rest are
# "audio decides": takes keep what was read, new text uses the right form.
APPLY_EVERYWHERE = {"naxon", "teva'oni (also tiv'oni)", "pikuadon"}


def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path)
    a = ap.parse_args()
    src = a.source / "data"
    HERE.mkdir(exist_ok=True)

    t = json.loads((src / "hebrew-terms.json").read_text())
    dump("hebrew-terms.json", {
        "note": "Canonical romanized Hebrew spellings (term) and the spellings to avoid (variants). Exported "
                f"{t.get('exported')} from the public Hebrew-Latin-Token-Classifier lexicon (data/terms.csv). Terms are lower case; "
                "casing lives in hebrew-term-casing.json.",
        "terms": [{k: x[k] for k in ("term", "category", "variants") if k in x} for x in t["terms"]]})

    c = json.loads((src / "hebrew-term-casing.json").read_text())
    dump("hebrew-term-casing.json", {k: c[k] for k in ("note", "cased", "unsure") if k in c})

    p = json.loads((src / "pronunciation-variants.json").read_text())
    dump("pronunciation-variants.json", {
        "note": "Israeli (Sephardi-based) and Ashkenazi spellings of the same word. Deliberate pairs: never rewrite one to the other.",
        "groups": [{k: g[k] for k in ("id", "kind", "he", "meaning", "israeli", "ashkenazi") if k in g} for g in p["groups"]]})

    d = json.loads((src / "transcript-decisions.json").read_text())
    dump("decisions.json", {
        "note": "Exact, case-sensitive rewrites on word boundaries (never inside a file name, URL or path). A `to` starting "
                "lower case keeps a capital at sentence start. `protect`: longer names a rewrite must not touch. "
                "`keep_apart`: forms that are different words, names or pronunciations; nothing rewrites them.",
        "rewrites": [{k: r[k] for k in ("from", "to", "date", "why") if k in r} for r in d["rewrites"]],
        "keep_apart": [{k: r[k] for k in ("key", "why", "date") if k in r} for r in d["keep_apart"]],
        "protect": d.get("protect", [])})

    m = json.loads((src / "manual-vocab-corrections.json").read_text())
    out = []
    for x in m["corrections"]:
        wrong = x["wrong"]
        forms = [w.strip() for w in wrong.replace("(also", ",").replace(")", "").split(",") if w.strip()]
        out.append({"date": x["date"], "wrong": forms, "right": x["right"], "meaning": x.get("meaning"),
                    "apply_everywhere": wrong in APPLY_EVERYWHERE})
    dump("manual-corrections.json", {
        "note": "Daniel's hand corrections. apply_everywhere=true: fix any text (LEX-004). false: the audio decides; "
                "flag only (LEX-005), because a take that said the old form keeps it. Casing corrections are also in decisions.json.",
        "corrections": out})
    print("synced", sorted(f.name for f in HERE.glob("*.json")))


if __name__ == "__main__":
    main()
