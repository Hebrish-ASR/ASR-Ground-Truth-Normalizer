"""Rule engine: a rule is metadata (rules/*.json) plus one or more passes (Python functions) that find spans.

A pass takes (text, ctx) and yields Edit(start, end, replacement). `replacement` is the suggested text for the
span; NO_SUGGESTION means "flag, nothing to suggest". `check` runs every pass on the original text; `fix` applies the
passes of auto-fixable rules one after another, in rule order, each on the output of the one before.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

DATA_ROOT = Path(os.environ.get("GTNORM_DATA", Path(__file__).resolve().parent.parent))
NO_SUGGESTION = None


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    replacement: str | None  # None: flag only, no suggestion


@dataclass
class Violation:
    rule: str
    span: tuple[int, int]
    text: str
    suggestion: str | None
    autofix: bool
    severity: str

    def as_dict(self):
        return {"rule": self.rule, "span": list(self.span), "text": self.text, "suggestion": self.suggestion,
                "autofix": self.autofix, "severity": self.severity}


Pass = Callable[[str, dict], Iterable[Edit]]


@dataclass
class Rule:
    id: str
    title: str
    category: str
    autofix: bool
    severity: str
    meta: dict
    passes: list[Pass] = field(default_factory=list)
    respect_protected: bool = True  # skip spans inside URLs, e-mail addresses, paths and file names


def load_json(rel):
    return json.loads((DATA_ROOT / rel).read_text(encoding="utf-8"))


def rule_files():
    return sorted((DATA_ROOT / "rules").glob("[0-9][0-9]-*.json"))


def load_meta():
    """Rule metadata in rulebook order: [(file stem, rule dict)]."""
    out = []
    for f in rule_files():
        doc = json.loads(f.read_text(encoding="utf-8"))
        for r in doc["rules"]:
            out.append({**r, "category": doc["category"]})
    return out


def sub_edits(rx: re.Pattern, fn: Callable[[re.Match, str], str | None | bool], text: str):
    """Edits for every match where fn returns a replacement different from the match. fn returns False for no
    violation, None to flag without a suggestion, or a string."""
    for m in rx.finditer(text):
        rep = fn(m, text)
        if rep is False or rep == m.group(0):
            continue
        yield Edit(m.start(), m.end(), rep)


def apply_edits(text: str, edits: list[Edit]) -> str:
    """Apply the edits with a replacement, left to right, skipping any that overlap an earlier one."""
    out, pos = [], 0
    for e in sorted((e for e in edits if e.replacement is not None), key=lambda e: (e.start, -e.end)):
        if e.start < pos:
            continue
        out.append(text[pos:e.start])
        out.append(e.replacement)
        pos = e.end
    out.append(text[pos:])
    return "".join(out)


# --- protected spans: URLs, e-mail addresses, paths, file names, CLI flags -------------------------------------------
PROTECTED = re.compile(
    r"https?://\S+|www\.\S+|\b[\w.+-]+@[\w-]+\.[\w.]+|"          # URLs, e-mail
    r"(?<!\w)(?:~|\.{1,2})?/[\w.~/-]+|"                           # /paths, ~/paths, ./paths
    r"\b[\w-]+(?:\.[\w-]+)*\.(?:json|ya?ml|md|txt|py|js|ts|mjs|sh|toml|csv|html?|css|wav|flac|mp3|nemo|gguf|onnx|"
    r"sqlite|db|log|ini|conf|cfg|env|lock|png|jpe?g|pdf|zip|tar|gz)\b|"  # file names
    r"\b[\w-]+\.(?:com|org|net|io|ai|app|dev|co|il|uk)(?:/\S*)?|"    # bare domains
    r"(?<!\w)--?[a-z][\w-]*")                                     # CLI flags


def protected_spans(text):
    return [m.span() for m in PROTECTED.finditer(text)]


def inside(span, spans):
    a, b = span
    return any(x <= a and b <= y for x, y in spans)


# --- exemptions by task ------------------------------------------------------------------------------------------------
_EXEMPT = None


def exemptions():
    global _EXEMPT
    if _EXEMPT is None:
        doc = load_json("rules/exemptions.json")
        groups = {k: set(v) for k, v in doc["task_groups"].items()}
        skips = []
        for s in doc["skip"]:
            tasks = set()
            for t in s["tasks"]:
                tasks |= groups[t[1:]] if t.startswith("@") else {t}
            skips.append((tasks, set(s["rules"]), s.get("kind_or_source_contains", [])))
        _EXEMPT = skips
    return _EXEMPT


_BY_RULE = {}


def _matches(rule_id, pattern):
    return pattern == "*" or rule_id == pattern or (pattern.endswith("*") and rule_id.startswith(pattern[:-1]))


def skipped(rule_id, ctx):
    if not ctx or not (ctx.get("task") or ctx.get("kind") or ctx.get("source")):
        return False
    if rule_id not in _BY_RULE:
        _BY_RULE[rule_id] = [(tasks, markers) for tasks, rules, markers in exemptions() if any(_matches(rule_id, r) for r in rules)]
    task = ctx.get("task")
    hay = None
    for tasks, markers in _BY_RULE[rule_id]:
        if task in tasks:
            return True
        if markers:
            hay = hay if hay is not None else " ".join(str(ctx.get(k) or "") for k in ("kind", "source")).lower()
            if any(mk in hay for mk in markers):
                return True
    return False
