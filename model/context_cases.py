"""Context cases for the model normaliser: forms the rules can only flag, labelled by an LLM (2026-12-09).

Called by `build_pairs.py context`. Writes model/data/sources/context_llm.raw.jsonl (every item the model returned,
with its call id) and model/data/sources/context_llm.jsonl (items that pass the gtnorm checks below). Spend is
logged by ASR-Training's scripts/llm.py to ASR-Training/data/llm-usage.jsonl under stage "gtnorm-model:context".

Run from the ASR-Training checkout so with-secrets finds the OpenRouter key:
  cd ~/repos/github/audio-dictation/ASR-Training && with-secrets python3 ../ASR-Ground-Truth-Normalizer/model/build_pairs.py context
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASR_TRAINING = Path.home() / "repos/github/audio-dictation/ASR-Training"
RAW = HERE / "data/sources/context_llm.raw.jsonl"
OUT = HERE / "data/sources/context_llm.jsonl"
MODEL = "deepseek/deepseek-v4.1-flash"
STAGE = "gtnorm-model:context"
BUDGET_USD = 0.40  # of the 0.60 approved for this part; the rest is headroom

COMMON = """You write training data for a text normaliser of English ASR transcripts (Israeli English, some romanized Hebrew).
House style for the target: digits for numbers of 10 and above (1,500 with commas), words for zero to nine in ordinary counts,
$20, €18, £6, 50 NIS (amount then NIS), 7 PM, 27C, 5 km, 16 GB, 40%. Straight apostrophes only, no semicolons, no dashes,
no double quotes, no brackets. Every item is one or two complete sentences (6 to 35 words) ending in . ? or !
The target changes ONLY the ambiguous span; every other word, comma and letter of the input stays identical.
Return JSON: {"items": [{"input": "...", "target": "...", "reading": "<one word label>"}, ...]}"""

CASES = {
    "pounds": """Case: the word "pounds" after a number. Money (British pounds sterling) is written £N in the target:
"It cost 6 pounds" -> "It cost £6", "twelve pounds fifty" is NOT used (skip minor parts), "about 40 pounds a month" -> "about £40 a month",
"2.5 million pounds" -> "£2.5 million", "six pounds" (money, in words) -> "£6". Weight stays exactly as written in input and target:
"5 pounds of flour", "the baby is 8 pounds", "lost 10 pounds", "a 20 pound bag". Use reading "money" or "weight".
Half the items money (input with "pounds", target with £), half weight (input == target).""",
    "k": """Case: a number with k. A count is written in full digits in the target: "16k tokens" -> "16,000 tokens",
"about 3k people" -> "about 3,000 people", "50k downloads" -> "50,000 downloads". A money amount with k gets its currency:
"$80k a year" -> "$80,000 a year", "300k NIS" -> "300,000 NIS". A memory or file size becomes KB: "a 64k buffer" -> "a 64 KB buffer".
Names stay as written: "4K TV", "4K video", "a 5K run", "8K display" (input == target). Use reading "count", "money", "size" or "name".
About 70% items that change, 30% names kept.""",
    "degrees": """Case: "degrees" after a number. A temperature is digits plus C with no space and no degree sign in the target:
"It was 27 degrees" (weather) -> "It was 27C", "minus four degrees" -> "-4C", "twenty-seven degrees outside" -> "27C outside",
"bake at 180 degrees" -> "bake at 180C", "a fever of 39 degrees" -> "a fever of 39C"; Fahrenheit only when stated: "95 degrees Fahrenheit" -> "95F".
An angle stays as written in input and target: "turn it 90 degrees", "a 45 degree angle", "a 360 degree view", "rotate the image 180 degrees".
Also kept: academic degrees, "third-degree burns", "to some degree". Use reading "temperature", "angle" or "other".
Half temperature items (they change), half angle or other (input == target).""",
    "half": """Case: "half" or "quarter" next to a number. A clock time is written H:MM in the target, 12-hour, never 19:30:
"Pick me up at half seven" (Irish and British for 7:30) -> "Pick me up at 7:30", "half past seven" -> "7:30",
"quarter past three" -> "3:15", "quarter to four" -> "3:45", "by half nine tonight" -> "by 9:30 tonight".
Not a time, kept exactly (input == target): quantities and fractions such as "cut the three loaves in half", "half of the three teams",
"half a dozen", "three and a half kilos" stays as written, "a quarter of the five", "half three-quarters of them". Use reading "time" or "quantity".
About 60% times (they change), 40% quantities (kept).""",
    "hebrew": """Case: romanized Hebrew words whose misspelling is also an English word. In Israeli English the canonical spellings are
chag (holiday: "chag sameach"; never "hag"), cham (hot: "it's so cham today"; never "ham"), mamash (really: "it's mamash far"; never "mamas"),
moreh (teacher: "the kids' moreh"; never "more"), olah (a woman immigrant: "she's an olah"; never "ola"). The input uses the English-looking
misspelling in a Hebrew sense; the target uses the canonical lowercase spelling (capital only at sentence start).
Kept exactly (input == target): genuine English uses such as "an old hag", "a ham sandwich", "can I have more coffee", "the mamas and the papas",
"Ola" (the ride app or the Spanish greeting), "Ham" (Noah's son). Use reading "hebrew" or "english".
About 60% Hebrew uses (they change), 40% English uses (kept).""",
    "millions": """Case: a count abbreviated with M or B. A count is written out in the target: "10M downloads" -> "10 million downloads",
"over 2B users" -> "over 2 billion users", "1.5M views" -> "1.5 million views". A model size stays as written (input == target):
"a 135M model", "the 1.7B checkpoint", "70B parameters", "a 3B model". Use reading "count" or "model-size". About 60% counts, 40% sizes.""",
}
TOPICS = ["shopping in Jerusalem", "a trip to London", "cooking at home", "the weather this week", "a software project", "training a speech model",
          "a news report", "family plans", "army reserve duty", "school and kids", "a doctor's visit", "renting a flat", "a startup's funding",
          "sport and running", "a holiday in Israel", "hardware and computers", "a WhatsApp message to a friend", "a podcast",
          "the stock market", "DIY at home", "a bakery", "the Irish countryside", "a wedding", "the car and petrol"]
CALLS_PER_CASE = 10
ITEMS_PER_CALL = 25


def _llm():
    sys.path.insert(0, str(ASR_TRAINING / "scripts"))
    import llm  # ASR-Training/scripts/llm.py: chat_json, pmap, spend
    return llm


def generate():
    llm = _llm()
    before = llm.spend(STAGE)
    if before > BUDGET_USD:
        sys.exit(f"spend so far ${before:.3f} is over the budget ${BUDGET_USD}")
    jobs = []
    rnd = random.Random(20261209)
    for case in CASES:
        for i in range(CALLS_PER_CASE):
            topics = rnd.sample(TOPICS, 4)
            jobs.append((case, i, topics))

    def run(job):
        case, i, topics = job
        user = (CASES[case] + f"\n\nWrite {ITEMS_PER_CALL} varied items. Topics to draw on: {', '.join(topics)}. "
                "Vary the sentence shape and the number; numbers in the input may be digits or words. "
                "No two items alike. Make sure every target follows the house style exactly.")
        try:
            out = llm.chat_json(MODEL, COMMON, user, stage=STAGE, temperature=0.9)
        except Exception as e:  # noqa: BLE001 - one failed call should not stop the batch
            print(f"{case} {i}: {e}", file=sys.stderr)
            return []
        return [{**it, "case": case, "call": f"{case}-{i:02d}"} for it in (out.get("items") or []) if isinstance(it, dict)]

    rows = [r for batch in llm.pmap(run, jobs, workers=8) for r in batch]
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with RAW.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    spent = llm.spend(STAGE)
    print(f"{len(rows)} raw items, this run ${spent - before:.4f}, stage total ${spent:.4f}")


WORD = re.compile(r"\S+")


def _changed_tokens(a, b):
    import difflib
    ta, tb = a.split(), b.split()
    sm = difflib.SequenceMatcher(a=ta, b=tb, autojunk=False)
    return sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")


# Raw line numbers rejected on the hand read of 2026-12-09 (50 random kept items plus every changed hag/ham item):
# nonsense sentences or a Hebrew sense the sentence does not support.
HAND_DROPS = {988, 1018, 1097, 1152, 1170, 1174}
KEEP_READINGS = {"weight", "name", "angle", "other", "quantity", "english", "model-size"}


def validate(drop_ids=HAND_DROPS):
    """Keep items whose target conforms (gtnorm check: no auto-fix violation), whose change is local (at most 5 tokens),
    and whose label agrees with whether input and target differ. drop_ids: raw line numbers rejected on a hand read."""
    import gtnorm
    out, why = [], {}
    seen = set()
    for n, line in enumerate(RAW.read_text().splitlines()):
        r = json.loads(line)
        inp, tgt, reading = (r.get("input") or "").strip(), (r.get("target") or "").strip(), (r.get("reading") or "").strip().lower()
        reason = None
        if n in drop_ids:
            reason = "hand-read"
        elif not inp or not tgt or len(inp) > 600:
            reason = "empty-or-long"
        elif (inp, tgt) in seen:
            reason = "duplicate"
        elif any(v.autofix for v in gtnorm.check(tgt)) or gtnorm.fix(tgt)[0] != tgt:
            reason = "target-not-conforming"
        elif (reading in KEEP_READINGS) != (inp == tgt):
            reason = "label-mismatch"
        elif _changed_tokens(inp, tgt) > 5:
            reason = "change-not-local"
        if reason:
            why[reason] = why.get(reason, 0) + 1
            continue
        seen.add((inp, tgt))
        out.append({"input": inp, "target": tgt, "case": r["case"], "reading": reading, "call": r["call"], "raw_line": n})
    with OUT.open("w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out)} kept; dropped {why}")
    return out
