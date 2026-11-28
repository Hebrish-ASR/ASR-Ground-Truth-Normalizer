"""CHR-*: the allowed character set and the mappings into it (twin of the training pipeline's to_vocab)."""
import re
import unicodedata

from .engine import Edit, NO_SUGGESTION, sub_edits

ALLOWED_MARKS = "!$%',-./:?"
ALLOWED = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 " + ALLOWED_MARKS + "£€")
HEBREW = re.compile(r"[֐-׿יִ-ﭏ]+(?:[\s'\"׳״-]*[֐-׿יִ-ﭏ]+)*")
ACCENTED = "[À-ÖØ-öø-ɏḀ-ỿ]"
# characters other rules map on purpose (so CHR-012 does not report them twice)
OWNED = set(";—–‘’“”\"()[]&+…₪°") | {"\t", "\n", "\r"}


def disallowed(text):
    return sorted({c for c in text if c not in ALLOWED and not c.isspace()})


def _clean(rep):
    return lambda m, t: rep


def p_semicolon(text, ctx):
    return sub_edits(re.compile(r"\s*;\s*"), _clean(", "), text)


def p_dash(text, ctx):
    return sub_edits(re.compile(r"\s*[—–‒―]\s*"), _clean(", "), text)


def p_spaced_hyphen(text, ctx):
    # " - " between words used as a dash; not "8 - 10" (a range) and not a minus before a digit
    return sub_edits(re.compile(r"(?<=[A-Za-z,])\s+-{1,2}\s+(?=[A-Za-z])"), lambda m, t: ", ", text)


def p_curly_apostrophe(text, ctx):
    return sub_edits(re.compile(r"[‘’ʼ′]"), _clean("'"), text)


def p_double_quotes(text, ctx):
    return sub_edits(re.compile(r"[\"“”„«»]"), _clean(""), text)


def p_brackets(text, ctx):
    return sub_edits(re.compile(r"[()\[\]{}]"), _clean(""), text)


def p_ampersand(text, ctx):
    return sub_edits(re.compile(r"\s*&\s*"), _clean(" and "), text)


def p_plus(text, ctx):
    cpp = [m.span() for m in re.finditer(r"\bC\+\+", text)]
    for a, b in cpp:
        yield Edit(a, b, "C plus plus")
    for m in re.finditer(r"\s*\+\s*", text):
        if any(a <= m.start() < b or a < m.end() <= b for a, b in cpp):
            continue
        yield Edit(m.start(), m.end(), " plus ")


def p_ellipsis(text, ctx):
    return sub_edits(re.compile("…"), _clean("..."), text)


def p_accents(text, ctx):
    def fold(m, t):
        s = m.group(0)
        out = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
        out = out.replace("ß", "ss").replace("æ", "ae").replace("Æ", "AE").replace("œ", "oe").replace("Œ", "OE") \
                 .replace("ø", "o").replace("Ø", "O").replace("ł", "l").replace("Ł", "L").replace("đ", "d")
        return out if all(c in ALLOWED for c in out) else NO_SUGGESTION
    return sub_edits(re.compile(ACCENTED + "+"), fold, text)


def p_hebrew_script(text, ctx):
    return sub_edits(HEBREW, lambda m, t: NO_SUGGESTION, text)


def p_other(text, ctx):
    for i, c in enumerate(text):
        if c in ALLOWED or c.isspace() or c in OWNED:
            continue
        if "֐" <= c <= "׿" or "יִ" <= c <= "ﭏ":
            continue  # CHR-011
        if re.match(ACCENTED, c):
            continue  # accented Latin: CHR-010
        if unicodedata.category(c) == "Mn":
            continue
        yield Edit(i, i + 1, NO_SUGGESTION)


def p_whitespace(text, ctx):
    yield from sub_edits(re.compile(r"[ \t\r\n   ]{2,}|[\t\r\n   ]"), _clean(" "), text)
    yield from sub_edits(re.compile(r"(?<=\S) +(?=[,.?!:](?:\s|$))"), _clean(""), text)
    yield from sub_edits(re.compile(r",(?:\s*,)+"), _clean(","), text)
    yield from sub_edits(re.compile(r",(?=[.?!])"), _clean(""), text)
    yield from sub_edits(re.compile(r"^\s+|\s+$"), _clean(""), text)


PASSES = {
    "CHR-001": [p_semicolon], "CHR-002": [p_dash], "CHR-003": [p_spaced_hyphen], "CHR-004": [p_curly_apostrophe],
    "CHR-005": [p_double_quotes], "CHR-006": [p_brackets], "CHR-007": [p_ampersand], "CHR-008": [p_plus],
    "CHR-009": [p_ellipsis], "CHR-010": [p_accents], "CHR-011": [p_hebrew_script], "CHR-012": [p_other],
    "CHR-013": [p_whitespace],
}
# Character rules apply inside URLs and paths too: the tokenizer cannot write the character wherever it is.
UNPROTECTED = set(PASSES)
