"""NUM-*, UNIT-*, CUR-*, TIME-*, DATE-*: written forms of numbers, units, money, times and dates.

The count, time, unit and AM/PM logic is a port of the training repo's scripts/conventions.py (2026-11-09, revised
2026-11-23) and the money-in-words logic of scripts/house_style.py (2026-11-09), so the checker and the fixer agree
with what the pipeline already enforced.
"""
import re

from .engine import Edit, NO_SUGGESTION, sub_edits

UNITS = "zero one two three four five six seven eight nine".split()
TEENS = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
VAL = {w: i for i, w in enumerate(UNITS)} | {w: 10 + i for i, w in enumerate(TEENS)} | {w: 20 + 10 * i for i, w in enumerate(TENS)}
NUMWORD = "(?:" + "|".join(UNITS + TEENS + TENS + list(SCALES)) + ")"
NUMPHRASE = rf"(?:{NUMWORD}(?:[\s-]+(?:and[\s-]+)?{NUMWORD})*)"
NUM_GE10 = rf"(?:{'|'.join(TEENS + TENS + list(SCALES))})"
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
MONTH_ABBR = "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"

IDIOMS = re.compile("|".join([
    r"\b(?:hundreds|thousands|millions|billions|dozens|tens) of\b", r"\bone in a (?:million|thousand|hundred)\b",
    r"\bthanks a million\b", r"\ba million (?:times|things|questions|reasons|miles)\b", r"\btwenty-four seven\b",
    r"\bnineteen (?:eighties|nineties|seventies|sixties)\b",
    r"\bthe (?:twenties|thirties|forties|fifties|sixties|seventies|eighties|nineties)\b", r"\bat sixes and sevens\b",
    r"\bten to one\b", r"\bhundred percent sure\b", r"\bnine to five\b", r"\bten out of ten\b", r"\bon cloud nine\b",
    r"\bcatch[- ]twenty[- ]two\b", r"\beleventh hour\b", r"\bten times (?:better|worse|more|faster)\b"]), re.I)

DIGIT_OK_BEFORE = re.compile(
    r"(?:\b(?:at|by|until|till|from|before|after|around|about|to|version|v|room|gate|platform|line|level|step|"
    r"stage|option|season|episode|chapter|page|number|no\.|phase|tier|bus|route|floor|apartment|flat|"
    r"building|section|part|grade|class|question|item|point|day|week|month|plan|model|block|row|seat|"
    r"terminal|zone|area|exit|track|lane|channel|slide|figure|table|rule|round|game|act|scene|desktop|"
    r"monitor|screen|tab|psalm|verse|tofes|kita|bet|aleph)|[#№/x×-])\s*$", re.I)
AFTER_NAME = re.compile(r"(?<![.!?]\s)\b[A-Z][\w.+-]*\s*$")
DIGIT_OK_AFTER = re.compile(
    r"^(?:[.,:/x×-]\d|\s*(?:%|percent|per cent|a\.m\.|p\.m\.|am\b|pm\b|AM\b|PM\b|o'clock|"
    r"GB|MB|TB|KB|kB|GHz|MHz|B\b|K\b|M\b|k\b|km|kg|cm|mm|ml|mg|m\b|g\b|l\b|V\b|W\b|kW|kWh|"
    r"NIS|ILS|USD|EUR|GBP|million|billion|thousand|to\s+\d|or\s+\d|and\s+\d|-\d|\+|st\b|nd\b|rd\b|th\b|"
    r"in the (?:morning|afternoon|evening)|tonight|sharp|stars?\b|out of|x\b|"
    r"(?:pounds?|dollars?|euros?|quid|bucks|shekels?)\b|(?:giga|mega|kilo)?hertz\b|decibels?\b|(?:centi|milli|kilo)?met(?:er|re)s?\b|inch(?:es)?\b|degrees?\b|"
    r"volts?\b|watts?\b|amps?\b|feet\b|foot\b|bus\b|line\b|route\b|train\b|platform\b))", re.I)
COUNT_NOUN = re.compile(
    r"\s+(?:(?:more|other|new|big|small|large|extra|different|full|long|short|whole|separate|good|free|fresh|red|green|"
    r"blue|white|black|large|old|open|empty|cooked|boiled|main)\s+)?"
    r"(?!(?:is|was|has|this|as|us|its|does|goes|plus|vs|runs|works|needs|uses|gives|makes|supports|says|comes|looks|"
    r"takes|gets|adds|handles|lets|keeps|still|always|across|less|process|access|class|pass|address|business|"
    r"bus|gas|status|ships|writes|reads|lands|beats|beds?room)\b)(?:[a-z]+s|people|children|men|women|kids)\b")
UNIT_WORDS = [(r"kilomet(?:er|re)s?", "km"), (r"kilograms?|kilos?", "kg"), (r"centimet(?:er|re)s?", "cm"),
              (r"millimet(?:er|re)s?", "mm"), (r"millilit(?:er|re)s?", "ml"), (r"milligrams?", "mg"),
              (r"gigabytes?", "GB"), (r"megabytes?", "MB"), (r"terabytes?", "TB"), (r"kilobytes?", "KB")]
NUM = r"\d[\d,]*(?:\.\d+)?"


def words_to_int(s):
    """'one hundred and fifty' -> 150; None when it is not one number ('twenty twenty', 'ten ten')."""
    toks = [t for t in re.split(r"[\s-]+", s.lower()) if t and t != "and"]
    total, cur, last = 0, 0, None
    for t in toks:
        if t in SCALES:
            if cur == 0 and last is None:
                cur = 1
            if SCALES[t] == 100:
                cur *= 100
            else:
                total += cur * SCALES[t]
                cur = 0
            last = "scale"
        else:
            v = VAL[t]
            if last == "unit" or (last == "tens" and v >= 10) or (last == "teen"):
                return None
            if last == "tens" and v < 10:
                cur += v
                last = "unit"
                continue
            cur += v
            last = "tens" if v >= 20 else "teen" if v >= 10 else "unit"
    return total + cur


def fmt(n):
    return f"{n:,}"


def at_sentence_start(text, i):
    head = text[:i].rstrip()
    return not head or head[-1] in ".!?:"


# ---- NUM-001 small counts in words -------------------------------------------------------------------------------------
def p_small_counts(text, ctx):
    def small(m, t):
        a = m.start()
        name = AFTER_NAME.search(t[:a])
        if name and name.start() == 0:
            name = None
        if m.group(1) == "1" or not COUNT_NOUN.match(t[m.end():]) or re.search(r"\b(?:plus|minus|times|equals)\s*$", t[:a], re.I):
            return False
        if DIGIT_OK_BEFORE.search(t[:a]) or name or DIGIT_OK_AFTER.match(t[m.end():]):
            return False
        if re.search(r"\d", t[:a][-25:] + t[m.end():][:25]):
            return False
        w = UNITS[int(m.group(1))]
        return w.capitalize() if at_sentence_start(t, a) else w
    return sub_edits(re.compile(r"(?<![\w.,:/$€£#-])([1-9])(?![\w.,:/%-]?\d)(?=\s+[a-z])"), small, text)


# ---- NUM-002 10 and above in digits -------------------------------------------------------------------------------------
def p_big_numbers(text, ctx):
    idioms = [m.span() for m in IDIOMS.finditer(text)]

    def in_idiom(a, b):
        return any(x <= a < y or x < b <= y for x, y in idioms)

    def big(m, t):
        s = m.group(0)
        if not re.search(rf"\b{NUM_GE10}\b", s, re.I) or in_idiom(m.start(), m.end()):
            return False
        if s.isupper() and len(s) > 1:
            return False
        if s[0].isupper() and m.start() > 0 and not re.search(r"(?:^|[.!?:]\s+|[\"“(]\s*)$", t[:m.start()]):
            return False
        if re.match(r"\s+labs\b", t[m.end():], re.I):
            return False
        if re.search(rf"\b(?:{'|'.join(UNITS)})\s+(?:or|to|and)\s+$", t[:m.start()], re.I):
            return False
        if s[0].isupper():
            return False  # no digits at a sentence start (2026-11-23)
        if re.match(r"a\s", s, re.I) and len(s.split()) == 2:
            return False
        if re.match(r"\s*(?:th\b|st\b|nd\b|rd\b)", t[m.end():]) or re.match(r"[\s-]+point\b", t[m.end():], re.I):
            return False
        if re.match(r"\s*(?:percent|per cent)\b", t[m.end():], re.I):
            return False  # NUM-003 writes N% in one step
        if all(w.lower() in SCALES or w.lower() in ("a", "and") for w in re.split(r"[\s-]+", s)):
            return False
        if s.split()[0].lower() in SCALES:
            return False  # "the 65 billion one": a scale word after digits, then a new number
        toks = re.split(r"[\s-]+", s.lower())
        if len(toks) == 2 and toks[1] in ("thousand", "million", "billion"):
            return f"{VAL[toks[0]]} {toks[1]}" if VAL.get(toks[0], 0) >= 10 else False
        n = words_to_int(re.sub(r"^(?:a)\s+", "one ", s, flags=re.I))
        if n is None or n < 10:
            return False
        return fmt(n)
    return sub_edits(re.compile(rf"(?<![\w-])(?:(?:a|one)\s+)?{NUMPHRASE}(?![\w-])", re.I), big, text)


# ---- NUM-003 percentages -------------------------------------------------------------------------------------------------
def p_percent(text, ctx):
    yield from sub_edits(re.compile(rf"({NUM})\s*(?:percent|per cent)\b", re.I), lambda m, t: m.group(1) + "%", text)
    yield from sub_edits(re.compile(r"(\d)\s+%"), lambda m, t: m.group(1) + "%", text)

    def words(m, t):
        if at_sentence_start(t, m.start()) or IDIOMS.search(t[max(0, m.start() - 4):m.end() + 6]):
            return False
        n = words_to_int(m.group(1))
        return f"{n}%" if n is not None else False
    yield from sub_edits(re.compile(rf"(?<![\w-])({NUMPHRASE})[\s-]+(?:percent|per cent)\b", re.I), words, text)


# ---- NUM-004 numbers in k ------------------------------------------------------------------------------------------------
def p_k_numbers(text, ctx):
    # suggestion is the count form; a size (I/O blocks, memory) should be KB instead, so this is flag-only
    return sub_edits(re.compile(r"(?<![\w.$€£])(\d[\d.,]*)k\b"),
                     lambda m, t: fmt(int(round(float(m.group(1).replace(",", "")) * 1000))), text)


# ---- NUM-005 abbreviated scales: bn, tn, and M/B/T after a currency symbol ---------------------------------------------
SCALE_ABBR = {"k": "thousand", "K": "thousand", "m": "million", "M": "million", "mn": "million", "bn": "billion",
              "B": "billion", "b": "billion", "tn": "trillion", "T": "trillion", "t": "trillion"}


def p_scale_abbr(text, ctx):
    # always a count: $2M, €1.4bn, £40m, £2.7tn, 1bn people
    yield from sub_edits(re.compile(rf"([$€£])({NUM})(M|m|mn|bn|B|b|tn|T|t)\b"),
                         lambda m, t: f"{m.group(1)}{m.group(2)} {SCALE_ABBR[m.group(3)]}", text)
    yield from sub_edits(re.compile(rf"(?<![\w$€£.])({NUM})(bn|tn|mn)\b"),
                         lambda m, t: f"{m.group(1)} {SCALE_ABBR[m.group(2)]}", text)


def p_scale_abbr_flag(text, ctx):
    # "10M downloads", "1T tokens": a count shown abbreviated, unless it is a model size (135M, 7B are names)
    def f(m, t):
        after = t[m.end():m.end() + 40]
        if re.match(r"[\s-]*(?:parameters?|params?|models?|checkpoints?|variants?|-?(?:instruct|base|chat))\b", after, re.I):
            return False
        if m.group(2) == "B":
            return False  # model sizes: NUM-006
        if re.search(r"\b[A-Z][\w-]*\s+$", t[:m.start()]) and not at_sentence_start(t, m.start()):
            return False  # part of a model name: "Parakeet TDT CTC 110M"
        return f"{m.group(1)} {SCALE_ABBR[m.group(2)]}"
    return sub_edits(re.compile(rf"(?<![\w$€£.\-/])({NUM})(M|T)\b(?![-.]\w)"), f, text)


# ---- NUM-006 model sizes: 3B, 0.6B, 70B (digits, capital letter, no space) -------------------------------------------
SIZE_WORD = rf"(?:{'|'.join(UNITS[1:] + TEENS + TENS)})(?:[\s-]+(?:{'|'.join(UNITS[1:])}))?"


def p_model_size(text, ctx):
    ctxw = r"(?=[\s-]+(?:parameters?|params?|models?|checkpoints?|dense|MoE|version|variant|instruct|base|in\b|on\b|and\b|or\b|is\b|was\b|to\b|for\b)|[\s,.?!:]|$)"

    def words(m, t):
        n = words_to_int(m.group(1))
        if n is None or (m.start() > 0 and re.search(r"\b(?:plan|vitamin|type|grade|class|option|side|row|block)\s+$", t[:m.start()], re.I)):
            return False
        return f"{n}{m.group(2)}"
    yield from sub_edits(re.compile(rf"(?<![\w-])({SIZE_WORD})[\s-]+(?-i:(B|M))\b{ctxw}", re.I), words, text)
    yield from sub_edits(re.compile(rf"(?<![\w.-])(\d+(?:\.\d+)?) (B)\b{ctxw}"),
                         lambda m, t: False if re.search(r"\b(?:plan|vitamin|type|grade)\s+$", t[:m.start()], re.I)
                         else f"{m.group(1)}{m.group(2)}", text)


def p_model_size_case(text, ctx):
    return sub_edits(re.compile(r"(?<![\w.-])(\d+(?:\.\d+)?)(b)(?=[\s-]+(?:parameters?|params?|models?|instruct|base|chat)\b)"),
                     lambda m, t: m.group(1) + "B", text)


# ---- NUM-007 decimals said in words (flag) -----------------------------------------------------------------------------
def p_decimal_words(text, ctx):
    def f(m, t):
        a = words_to_int(m.group(1))
        digs = [VAL.get(w.lower()) for w in re.split(r"[\s-]+", m.group(2))]
        if a is None or any(d is None or d > 9 for d in digs):
            return NO_SUGGESTION
        return f"{a}." + "".join(str(d) for d in digs)
    return sub_edits(re.compile(rf"(?<![\w-])({NUMPHRASE})[\s-]+point[\s-]+((?:{'|'.join(UNITS)})(?:[\s-]+(?:{'|'.join(UNITS)}))*)\b", re.I), f, text)


# ---- NUM-008 large numbers without thousands separators -----------------------------------------------------------------
def p_grouping(text, ctx):
    def f(m, t):
        before, after = t[max(0, m.start() - 12):m.start()], t[m.end():m.end() + 3]
        if re.search(r"(?:port|pin|code|id|#|no\.|number|zip|extension|ext\.?)\s*$", before, re.I) or re.match(r"[\w.:/-]", after):
            return False
        return fmt(int(m.group(0)))
    return sub_edits(re.compile(r"(?<![\w.,:/$€£#+-])\d{5,}(?![\w,]|\.\d)"), f, text)


# ---- UNIT-001/002/003 --------------------------------------------------------------------------------------------------
def p_unit_words(text, ctx):
    for rx, ab in UNIT_WORDS:
        if ab == "KB":
            continue
        yield from sub_edits(re.compile(rf"\b({NUM})\s+(?:{rx})\b(?! per hour)", re.I), lambda m, t, ab=ab: f"{m.group(1)} {ab}", text)


def p_unit_space(text, ctx):
    for _, ab in UNIT_WORDS:
        yield from sub_edits(re.compile(rf"\b({NUM})({ab})\b(?![/-]\w)"), lambda m, t: f"{m.group(1)} {m.group(2)}", text)


def p_speed(text, ctx):
    return sub_edits(re.compile(rf"\b({NUM})\s+(?:km|kilomet(?:er|re)s?) (?:per|an) hour\b", re.I), lambda m, t: f"{m.group(1)} km/h", text)


# ---- UNIT-004 temperatures: 27C ---------------------------------------------------------------------------------------
def p_temperature(text, ctx):
    yield from sub_edits(re.compile(rf"(-?{NUM})\s*(?:°\s*|degrees?\s+|º\s*)(C|F|Celsius|centigrade|Fahrenheit)\b", re.I),
                         lambda m, t: f"{m.group(1)}{'F' if m.group(2).lower().startswith('f') else 'C'}", text)
    yield from sub_edits(re.compile(rf"(-?{NUM}) (C|F)\b(?=[\s,.?!]|$)(?! (?:plus|sharp|major|minor)\b)"),
                         lambda m, t: False if re.search(r"\b(?:grade|vitamin|plan|type|option)\s+$", t[:m.start()], re.I)
                         else m.group(1) + m.group(2), text)


def p_temperature_degrees(text, ctx):
    return sub_edits(re.compile(rf"(-?{NUM})\s*(?:degrees?\b|°)(?!\s*(?:C|F|Celsius|Fahrenheit|centigrade)\b)(?!\s*(?:of|angle|turn|rotation|north|south|east|west|\d+ minutes)\b)", re.I),
                     lambda m, t: NO_SUGGESTION, text)


# ---- CUR-* ---------------------------------------------------------------------------------------------------------------
SHEKELS = re.compile(rf"({NUM}(?: (?:million|billion|thousand))?) shekels?\b(?! (?:notes?|coins?|bills?)\b)", re.I)


def p_shekels(text, ctx):
    return sub_edits(SHEKELS, lambda m, t: f"{m.group(1)} NIS", text)


def p_shekel_layout(text, ctx):
    yield from sub_edits(re.compile(rf"₪\s?({NUM}(?: (?:million|billion|thousand))?)"), lambda m, t: f"{m.group(1)} NIS", text)
    yield from sub_edits(re.compile(rf"({NUM})\s?₪"), lambda m, t: f"{m.group(1)} NIS", text)
    yield from sub_edits(re.compile(rf"\b(?:NIS|ILS)\s?({NUM}(?: (?:million|billion|thousand))?)\b"), lambda m, t: f"{m.group(1)} NIS", text)
    yield from sub_edits(re.compile(rf"\b({NUM})(?:NIS|ILS)\b"), lambda m, t: f"{m.group(1)} NIS", text)
    yield from sub_edits(re.compile(rf"\b({NUM}(?: (?:million|billion|thousand))?) ILS\b"), lambda m, t: f"{m.group(1)} NIS", text)


def p_dollar_euro(text, ctx):
    yield from sub_edits(re.compile(rf"(?<![\w$€£.,-])({NUM}(?: (?:million|billion|trillion))?) (?:dollars?|bucks|USD)\b(?! bills?\b)(?! (?:shekels?|yen|euros?|francs?|pounds?)\b)"),
                         lambda m, t: f"${m.group(1)}", text)
    yield from sub_edits(re.compile(rf"(?<![\w$€£.,-])({NUM}(?: (?:million|billion|trillion))?) (?:euros?|EUR)\b(?! (?:shekels?|dollars?|yen|francs?|pounds?)\b)"), lambda m, t: f"€{m.group(1)}", text)


def p_iso_prefix(text, ctx):
    """CUR-009 (Daniel, 2026-12-09: "USD for dollar amounts where we're using the dollar symbol as a convention"): an ISO code or US$ before
    the amount is the prefix symbol; ILS before the amount is N NIS."""
    sym = {"USD": "$", "US$": "$", "EUR": "€", "GBP": "£"}
    yield from sub_edits(re.compile(rf"(?<![\w$€£])(USD|US\$|EUR|GBP) ?({NUM}(?: (?:million|billion|trillion))?)(?![\w.,]*\d)"),
                         lambda m, t: f"{sym[m.group(1)]}{m.group(2)}", text)
    yield from sub_edits(re.compile(rf"(?<![\w$€£])ILS ?({NUM}(?: (?:million|billion|trillion))?)(?![\w.,]*\d)"), lambda m, t: f"{m.group(1)} NIS", text)


def p_pounds(text, ctx):
    def f(m, t):
        if re.match(r"\s+(?:of|in weight|heavier|lighter|overweight)\b", t[m.end():], re.I) or re.search(r"\b(?:weigh\w*|lost|gained)\s+$", t[:m.start()], re.I):
            return False
        return f"£{m.group(1)}"
    return sub_edits(re.compile(rf"(?<![\w$€£.,-])({NUM}) (?:pounds?|quid|GBP)\b"), f, text)


def p_symbol_after(text, ctx):
    return sub_edits(re.compile(rf"(?<![\w$€£])({NUM})\s?([$€£])(?!\d)"), lambda m, t: f"{m.group(2)}{m.group(1)}", text)


MONEY_NUMW = "|".join(sorted([*UNITS, *TEENS, *TENS, "hundred", "thousand", "million", "a", "and"], key=len, reverse=True))
CUR_WORD = {"shekel": "NIS", "shekels": "NIS", "euro": "€", "euros": "€", "dollar": "$", "dollars": "$",
            "bucks": "$", "pound": "£", "pounds": "£", "quid": "£"}
MONEY = re.compile(rf"\b((?:(?:{MONEY_NUMW})[\s-]+)*?(?:{MONEY_NUMW}))\s+({'|'.join(CUR_WORD)})\b", re.I)


def p_money_words(text, ctx):
    def f(m, t):
        words, cur = m.group(1), m.group(2).lower()
        before, after = t[:m.start()], t[m.end():]
        if re.search(r"(point|,)\s*$", before, re.I) or re.match(rf"\s+(?!and\b|a\b)(?:{MONEY_NUMW})\b", after, re.I) \
                or re.match(r"(?i)and\b", words) or re.fullmatch(r"(?i)a|and|a and", words.strip()):
            return False
        if cur in ("pound", "pounds") and re.match(r"\s+(?:of|heavier|lighter)\b", after, re.I):
            return False
        if cur.startswith("shekel") and re.match(r"\s+(?:notes?|coins?|bills?)\b", after, re.I):
            return False
        if IDIOMS.search(t[max(0, m.start() - 2):m.end()]):
            return False
        n = words_to_int(re.sub(r"(?i)^a\b", "one", words))
        if n is None or n == 0:
            return False
        num = f"{n // 1_000_000} million" if n >= 1_000_000 and n % 1_000_000 == 0 else (fmt(n) if n >= 1000 else str(n))
        sym = CUR_WORD[cur]
        out = f"{num} NIS" if sym == "NIS" else f"{sym}{num}"
        return out
    return sub_edits(MONEY, f, text)


def p_minor_units(text, ctx):
    return sub_edits(re.compile(r"\b\d+\s+(?:cents?|agorot|agora|pence)\b", re.I), lambda m, t: NO_SUGGESTION, text)


def p_yen(text, ctx):
    return sub_edits(re.compile(rf"¥\s?({NUM})"), lambda m, t: f"{m.group(1)} yen", text)


# ---- TIME-* ------------------------------------------------------------------------------------------------------------
def p_ampm(text, ctx):
    yield from sub_edits(re.compile(r"(?<![\d:])(\d{1,2}(?::\d\d)?)\s?([ap])\.m\.(?=\s*$)", re.I), lambda m, t: f"{m.group(1)} {m.group(2).upper()}M.", text)
    yield from sub_edits(re.compile(r"(?<![\d:])(\d{1,2}(?::\d\d)?)\s?([ap])\.m\.(?=\W|$)(?!\s*$)", re.I), lambda m, t: f"{m.group(1)} {m.group(2).upper()}M", text)
    yield from sub_edits(re.compile(r"(?<!\b(?:Plus|Mini) )(?<!\bPro )(?<!\bMax )(?<![\d:])(\d{1,2}(?::\d\d)?)\s?([AaPp])[Mm]\b"),
                         lambda m, t: f"{m.group(1)} {m.group(2).upper()}M", text)  # not a product name (Shelly Plus 1PM)


def p_times_words(text, ctx):
    word = "|".join(UNITS[1:] + TEENS[:3])
    yield from sub_edits(re.compile(rf"\b({word})(\s+o'clock)", re.I), lambda m, t: str(VAL[m.group(1).lower()]) + m.group(2), text)
    mins = {"thirty": "30", "fifteen": "15", "forty five": "45", "forty-five": "45"}
    pat = (rf"\b(at|by|until|from|around|before|after)\s+({word})(?:[\s-]+(thirty|fifteen|forty[\s-]five))?"
           rf"(?=\s+(?:in the (?:morning|afternoon|evening)|tonight|tomorrow|sharp|[AP]M\b))")
    yield from sub_edits(re.compile(pat, re.I),
                         lambda m, t: f"{m.group(1)} {VAL[m.group(2).lower()]}" + (f":{mins[m.group(3).lower()]}" if m.group(3) else ""), text)


def p_half_past(text, ctx):
    word = "|".join(UNITS[1:] + TEENS[:3])

    def f(m, t):
        h = m.group(2)
        n = int(h) if h.isdigit() else VAL[h.lower()]
        mm = {"half": "30", "quarter past": "15", "quarter to": "45"}
        key = m.group(1).lower().replace(" past", "") if m.group(1).lower().startswith("half") else m.group(1).lower()
        if key.startswith("quarter to"):
            n = n - 1 or 12
        return f"{n}:{mm['half' if key.startswith('half') else key]}"
    return sub_edits(re.compile(rf"\b(half past|half|quarter past|quarter to) ({word}|1[0-2]|[1-9])\b(?!\s+(?:of|a|an|the|hours?|minutes?|days?)\b)", re.I), f, text)


# ---- DATE-* ------------------------------------------------------------------------------------------------------------
def p_date_ordinal(text, ctx):
    yield from sub_edits(re.compile(rf"\b({MONTHS}|{MONTH_ABBR}\.?) (\d{{1,2}})(?:st|nd|rd|th)\b"), lambda m, t: f"{m.group(1)} {m.group(2)}", text)


def p_day_month(text, ctx):
    ords = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
            "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
            "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "thirtieth": 30}

    def f(m, t):
        d = m.group(1)
        if d.isdigit():
            n = int(d)
        else:
            parts = re.split(r"[\s-]+", d.lower())
            n = (20 if parts[0] == "twenty" else 30 if parts[0] == "thirty" else 0) + ords.get(parts[-1], 0) if len(parts) == 2 else ords.get(parts[0])
        return f"{m.group(2)} {n}" if n else NO_SUGGESTION
    ordw = "|".join(ords) + "|(?:twenty|thirty)[\\s-](?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)"
    yield from sub_edits(re.compile(rf"\b(?:the )?(\d{{1,2}}|{ordw})(?:st|nd|rd|th)? of ({MONTHS})\b"), f, text)
    yield from sub_edits(re.compile(rf"(?<![\w,.:])(\d{{1,2}}) ({MONTHS})\b(?! \d{{1,2}}\b)"),
                         lambda m, t: f"{m.group(2)} {m.group(1)}", text)


def p_date_year_comma(text, ctx):
    return sub_edits(re.compile(rf"\b({MONTHS}) (\d{{1,2}}) ((?:19|20)\d\d)\b"), lambda m, t: f"{m.group(1)} {m.group(2)}, {m.group(3)}", text)


PASSES = {
    "NUM-001": [p_small_counts], "NUM-002": [p_big_numbers], "NUM-003": [p_percent], "NUM-004": [p_k_numbers],
    "NUM-005": [p_scale_abbr], "NUM-006": [p_model_size], "NUM-007": [p_decimal_words], "NUM-008": [p_grouping],
    "NUM-009": [p_scale_abbr_flag], "NUM-010": [p_model_size_case],
    "UNIT-001": [p_unit_words], "UNIT-002": [p_unit_space], "UNIT-003": [p_speed], "UNIT-004": [p_temperature],
    "UNIT-005": [p_temperature_degrees],
    "CUR-001": [p_shekels], "CUR-002": [p_shekel_layout], "CUR-003": [p_dollar_euro], "CUR-004": [p_pounds],
    "CUR-005": [p_symbol_after], "CUR-006": [p_money_words], "CUR-007": [p_minor_units], "CUR-008": [p_yen], "CUR-009": [p_iso_prefix],
    "TIME-001": [p_ampm], "TIME-002": [p_times_words], "TIME-003": [p_half_past],
    "DATE-001": [p_date_ordinal], "DATE-002": [p_day_month], "DATE-003": [p_date_year_comma],
}
