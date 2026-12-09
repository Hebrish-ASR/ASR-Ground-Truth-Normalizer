"""Acceptance guard for a model-proposed normalisation.

`accept(input, output)` decides whether a rewrite proposed by the normaliser model may replace the input text.
The rulebook (`gtnorm`) stays the source of truth: the model may only fix what gtnorm can see, or make edits that
are provably formatting-only. Everything else is rejected and the input is kept.

Usable locally (stdlib only, imports the checkout's `gtnorm`) and inside the Modal image (`/opt/gtnorm` on the path).

    python3 model/guard.py "It costs 50 shekels." "It costs 50 NIS."

Heuristic (all must hold; see model/TRAINING.md, "The guard"):

1. The output differs from the input (an unchanged output is "no_change": nothing to accept, the input stands).
2. gtnorm violations do not increase: for every rule id, the output has no more violations than the input
   (a multiset check, so trading one CUR-001 for one NUM-002 is rejected).
3. gtnorm violations decrease: the output has strictly fewer violations in total, OR every hunk is formatting-only
   (case 4b). Without this, a casing or spacing fix that gtnorm has no rule for could never be accepted, so 3 is
   relaxed for pure formatting diffs; a letters-changing edit always needs a violation to justify it.
4. Every changed hunk (word-level diff, punctuation split off) is justified, either
   a. by gtnorm: the hunk's input span overlaps a violation span found in the input, and is not much bigger than
      the violation (at most the violation's length plus SLACK_CHARS characters, so one violation cannot license
      rewriting the whole sentence); or
   b. as formatting-only: the letters of the hunk, lowercased, are the same on both sides after removing number
      words (zero ... trillion, ordinals, "point", "half", "a" next to a number word), unit words and abbreviations
      (kilometres/km, percent, degrees ...), currency words and codes (shekels/NIS, dollars/USD ...) and letter
      suffixes glued to a digit (1st, 5km, 3B, 7pm). So digits, symbols, punctuation, case and spacing may change;
      ordinary words may not.
"""
from __future__ import annotations

import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path

try:
    import gtnorm  # noqa: F401
except ImportError:  # running from the checkout without an install
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gtnorm import check  # noqa: E402

SLACK_CHARS = 20

_ONES = ("zero oh nought one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = "hundred hundreds thousand thousands million millions billion billions trillion trillions k".split()
_ORD = ("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth "
        "fifteenth sixteenth seventeenth eighteenth nineteenth twentieth thirtieth fortieth fiftieth sixtieth "
        "seventieth eightieth ninetieth hundredth thousandth millionth").split()
NUMBER_WORDS = set(_ONES + _TENS + _SCALES + _ORD + "point half halves quarter quarters dozen and".split())
UNIT_WORDS = set((
    "percent per cent degree degrees celsius centigrade fahrenheit c f "
    "kilometre kilometres kilometer kilometers km kms metre metres meter meters m centimetre centimetres centimeter "
    "centimeters cm millimetre millimetres millimeter millimeters mm mile miles mph kph kmh h hr hrs hour hours "
    "kilogram kilograms kilo kilos kg kgs gram grams g milligram milligrams mg tonne tonnes ton tons t "
    "litre litres liter liters l millilitre millilitres milliliter milliliters ml "
    "foot feet ft inch inches in ounce ounces oz pound pounds lb lbs "
    "second seconds sec secs s minute minutes min mins ms millisecond milliseconds "
    "byte bytes kilobyte kilobytes kb megabyte megabytes mb gigabyte gigabytes gb terabyte terabytes tb "
    "hertz hz khz mhz ghz watt watts w kw kilowatt kilowatts kwh volt volts v b bn "
    "am pm a p o clock"
).split())
CURRENCY_WORDS = set((
    "shekel shekels sheqel sheqels nis ils new israeli dollar dollars usd us buck bucks euro euros eur "
    "pound pounds sterling gbp quid cent cents agora agorot agorah pence penny pennies yen jpy"
).split())
REMOVABLE = NUMBER_WORDS | UNIT_WORDS | CURRENCY_WORDS

_TOKEN = re.compile(r"\w+|[^\w\s]")


def _tokens(s: str):
    return [(m.group(), m.start(), m.end()) for m in _TOKEN.finditer(s)]


def _letters_key(s: str) -> list[str]:
    """Lowercased letter runs of s, minus number/unit/currency words and suffixes glued to a digit."""
    out = []
    for m in re.finditer(r"[^\W\d_]+", s):
        w = m.group().lower()
        glued = m.start() > 0 and s[m.start() - 1].isdigit()
        if glued or w in REMOVABLE:
            continue
        out.append(w)
    return out


def _formatting_only(a: str, b: str) -> bool:
    has_num = bool(re.search(r"\d", a + b)) or any(w.lower() in NUMBER_WORDS for w in re.findall(r"[^\W\d_]+", a + b))
    ka, kb = _letters_key(a), _letters_key(b)
    if has_num:  # "a hundred" -> "100", "an hour" -> "1 h"
        ka = [w for w in ka if w not in ("a", "an")]
        kb = [w for w in kb if w not in ("a", "an")]
    return ka == kb and numbers(a) == numbers(b)


def hunks(inp: str, out: str):
    """Word-level diff hunks as (input_start, input_end, input_text, output_text) character spans."""
    ta, tb = _tokens(inp), _tokens(out)
    sm = difflib.SequenceMatcher(a=[t[0] for t in ta], b=[t[0] for t in tb], autojunk=False)
    res = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        a_start = ta[i1][1] if i1 < len(ta) else len(inp)
        a_end = ta[i2 - 1][2] if i2 > i1 else a_start
        b_start = tb[j1][1] if j1 < len(tb) else len(out)
        b_end = tb[j2 - 1][2] if j2 > j1 else b_start
        res.append((a_start, a_end, inp[a_start:a_end], out[b_start:b_end]))
    if not res and inp != out:  # whitespace-only difference
        res.append((0, len(inp), inp, out))
    return res


_SCALE = {"hundred": 100, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000,
          "trillion": 1_000_000_000_000, "k": 1_000, "m": 1_000_000, "mn": 1_000_000, "b": 1_000_000_000,
          "bn": 1_000_000_000}
_WORDVAL = {w: i + 1 for i, w in enumerate(_ONES[3:])} | {"zero": 0, "oh": 0, "nought": 0} | \
    {w: 20 + 10 * i for i, w in enumerate(_TENS)}
_NUMTOK = re.compile(r"\d[\d,]*(?:\.\d+)?(?:[kKmMbB]|bn|mn)?(?![\w])|\d[\d,]*(?:\.\d+)?|[^\W\d_]+|\S")


def numbers(s: str) -> Counter:
    """Every number s states, as values: '50 million' and 'fifty million' -> 50000000, '5,000' -> 5000,
    '3B' -> 3000000000, 'zero point six' -> 0.6, 'seven thirty' -> 7 and 30 (like '7:30')."""
    vals: list[float] = []
    total, cur, last = 0.0, 0.0, None  # last: None | "unit" | "teen" | "tens" | "scale" | "digit" | "point"
    dec, decpos = False, 0

    def flush():
        nonlocal total, cur, last, dec, decpos
        if last is not None:
            vals.append(round(total + cur, 6))
        total, cur, last, dec, decpos = 0.0, 0.0, None, False, 0

    for m in _NUMTOK.finditer(s):
        t = m.group()
        tl = t.lower()
        if t[0].isdigit():
            num = re.match(r"[\d,]*(?:\.\d+)?", t).group().replace(",", "")
            suf = t[len(re.match(r"[\d,.]*", t).group()):].lower()
            flush()
            cur, last = float(num), "digit"
            if suf in _SCALE:
                total, cur, last = cur * _SCALE[suf], 0.0, "scale"
        elif tl in _SCALE and tl not in ("k", "m", "b") and last is not None:
            if tl == "hundred":
                cur = (cur or 1) * 100
            else:
                total, cur = total + (cur or 1) * _SCALE[tl], 0.0
            last = "scale"
        elif tl in ("hundred", "thousand", "million", "billion", "trillion") and last is None:
            cur = 100.0 if tl == "hundred" else 0.0  # "a hundred", "a million"
            total, last = (0.0 if tl == "hundred" else float(_SCALE[tl])), "scale"
        elif tl == "point" and last in ("unit", "teen", "tens", "digit", "scale"):
            dec, decpos, last = True, 0, "point"
        elif tl in _WORDVAL:
            v = _WORDVAL[tl]
            if dec and v < 10:
                decpos += 1
                cur += v / (10 ** decpos)
                continue
            if last in ("unit", "teen", "digit", "point") or (last == "tens" and v >= 10):
                flush()
            cur += v
            last = "tens" if v >= 20 else "teen" if v >= 10 else "unit"
        elif tl == "and" and last in ("scale", "tens", "unit", "teen"):
            continue
        else:
            flush()
    flush()
    return Counter(vals)


def _touching(h, viols):
    a_start, a_end = h[0], h[1]
    out = []
    for v in viols:
        s, e = v.span
        overlap = min(a_end, e) - max(a_start, s)
        if (overlap > 0 or (a_start == a_end and s <= a_start <= e)) and (a_end - a_start) <= (e - s) + SLACK_CHARS:
            out.append(v)
    return out


def _justified_by(h, viols) -> bool:
    """The hunk sits on a gtnorm violation, adds no word that is not in the input hunk or a suggestion (or, for a
    flag with no suggestion, a near spelling of an input word: romanization variants), and states no number that
    the input hunk or a suggestion does not."""
    touching = _touching(h, viols)
    if not touching:
        return False
    sugg = " ".join(v.suggestion or "" for v in touching)
    allowed = set(_letters_key(h[2])) | set(_letters_key(sugg))
    fuzzy_ok = any(v.suggestion is None for v in touching)
    in_words = _letters_key(h[2])
    for w in _letters_key(h[3]):
        if w in allowed:
            continue
        if fuzzy_ok and any(difflib.SequenceMatcher(a=w, b=x).ratio() >= 0.75 for x in in_words):
            continue
        return False
    return not (numbers(h[3]) - (numbers(h[2]) | numbers(sugg)))


def accept(input: str, output: str, ctx: dict | None = None) -> dict:  # noqa: A002 (name from the spec)
    """Return {"accepted": bool, "reason": str, "violations_in": n, "violations_out": n, "hunks": [...]}.

    ctx is passed to gtnorm.check (task/kind/source exemptions)."""
    vin, vout = check(input, ctx), check(output, ctx)
    res = {"accepted": False, "reason": "", "violations_in": len(vin), "violations_out": len(vout), "hunks": []}
    if not output.strip():
        res["reason"] = "empty_output"
        return res
    if output == input:
        res["reason"] = "no_change"
        return res
    cin, cout = Counter(v.rule for v in vin), Counter(v.rule for v in vout)
    added = {r: n - cin[r] for r, n in cout.items() if n > cin[r]}
    if added:
        res["reason"] = "adds_violations:" + ",".join(sorted(added))
        return res
    all_fmt = True
    for h in hunks(input, output):
        fmt = _formatting_only(h[2], h[3])
        by_rule = _justified_by(h, vin)
        res["hunks"].append({"in": h[2], "out": h[3], "formatting_only": fmt, "gtnorm_span": by_rule})
        all_fmt &= fmt
        if not (fmt or by_rule):
            res["reason"] = "unjustified_edit"
            return res
    if len(vout) >= len(vin) and not all_fmt:
        res["reason"] = "no_violation_removed"
        return res
    res["accepted"] = True
    res["reason"] = "fixes_violations" if len(vout) < len(vin) else "formatting_only"
    return res


def guarded(input: str, output: str, ctx: dict | None = None) -> str:  # noqa: A002
    """The text to keep: the output if accepted, else the input."""
    return output if accept(input, output, ctx)["accepted"] else input


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: guard.py INPUT OUTPUT")
    print(json.dumps(accept(sys.argv[1], sys.argv[2]), ensure_ascii=False, indent=1))
