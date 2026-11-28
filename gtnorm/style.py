"""STY-*: house style, casing and punctuation of the sentence as a whole, and markup that must not appear."""
import re

from .engine import Edit, NO_SUGGESTION, sub_edits

MATE = re.compile(r"\b[Mm]ates?\b")  # case-sensitive: MATE (the Linux desktop) is a name


def fix_mate(t):
    """Port of house_style.fix_mate (2026-11-09): the vocative dropped, "my mate" -> "my friend"."""
    t = re.sub(r"^(Hey|Hi|Alright|Sorry|Cheers|Thanks|Oh|Look|Honestly|Right|Listen) mate([,!.])", r"\1\2", t)
    t = re.sub(r"(^|[.!?]\s+)Mate,\s+(\S)", lambda m: m.group(1) + m.group(2).upper(), t)
    t = re.sub(r",\s+mate([,.!?])", r"\1", t)
    t = re.sub(r"\b(a|my|our|your|his|her|their|the) mate\b", r"\1 friend", t)
    t = re.sub(r"\b(A|My|Our|Your|His|Her|Their|The) mate\b", r"\1 friend", t)
    t = re.sub(r"\b(a|my|our|your|his|her|their|the) mates\b", r"\1 friends", t)
    t = re.sub(r"\b(A|My|Our|Your|His|Her|Their|The) mates\b", r"\1 friends", t)
    return t


def p_mate(text, ctx):
    # flag only: the rewrite changes words ("my mate" -> "my friend"), which only an unread prompt may do;
    # fix_mate() above is the rewrite the prompt builders use
    return sub_edits(MATE, lambda m, t: NO_SUGGESTION, text)


def p_lower_start(text, ctx):
    m = re.match(r"\s*([a-z][\w'-]*)", text)
    if not m:
        return
    w = m.group(1)
    if re.match(r"[a-z]+[A-Z]", w) or re.search(r"\d", w) or w in {"iPhone", "iPad", "macOS", "iOS", "kubectl", "npm", "pnpm", "uv", "git", "pytest", "zoxide", "espanso", "safetensors", "dbt", "fal", "n8n"}:
        return  # product names written in lower case by their makers
    yield Edit(m.start(1), m.end(1), w[0].upper() + w[1:])


def p_terminal(text, ctx):
    t = text.rstrip().rstrip("\"'”’)]")
    if t and t[-1] not in ".?!":
        yield Edit(len(t), len(t), NO_SUGGESTION)


def p_spelled_letters(text, ctx):
    return sub_edits(re.compile(r"\b(?:[A-Z]-){2,}[A-Z]\b"), lambda m, t: NO_SUGGESTION, text)


def p_markup(text, ctx):
    yield from sub_edits(re.compile(r"<unk>|<[a-z_]+>|\[(?:[a-z ]+)\]|\((?:laughs?|coughs?|inaudible|crosstalk|pause)\)", re.I),
                         lambda m, t: NO_SUGGESTION, text)
    # lower case only (HMM is a hidden Markov model) and not quoted ('filler words like "um"')
    yield from sub_edits(re.compile(r"(?<![\w'\"-])(?:um+|uh+|erm+|uhm+|hmm+)(?![\w'\"-])"), lambda m, t: NO_SUGGESTION, text)


def p_phone(text, ctx):
    # Israeli numbers written as 054-555-0182 (docs: "Numbers", phone numbers)
    return sub_edits(re.compile(r"(?<![\w-])(0(?:5\d|[23489]|7\d))[ .]?(\d{3})[ .]?(\d{4})(?![\w-])"),
                     lambda m, t: False if "-" in m.group(0) else f"{m.group(1)}-{m.group(2)}-{m.group(3)}", text)


PASSES = {"STY-001": [p_mate], "STY-002": [p_lower_start], "STY-003": [p_terminal], "STY-004": [p_spelled_letters],
          "STY-005": [p_markup], "STY-006": [p_phone]}
