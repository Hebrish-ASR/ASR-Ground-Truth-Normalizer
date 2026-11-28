"""Rule registry, check and fix."""
from __future__ import annotations

from . import chars, lexicon, numbers, style
from .engine import Rule, Violation, apply_edits, inside, load_meta, protected_spans, skipped

IMPLEMENTATIONS = {**chars.PASSES, **numbers.PASSES, **lexicon.PASSES, **style.PASSES}
_RULES = None


def rules() -> list[Rule]:
    """Every rule, in rulebook order (that is also the order `fix` applies them in)."""
    global _RULES
    if _RULES is None:
        out = []
        for m in load_meta():
            passes = IMPLEMENTATIONS.get(m["id"])
            if passes is None:
                raise KeyError(f"rule {m['id']} has no implementation")
            out.append(Rule(m["id"], m["title"], m["category"], bool(m["autofix"]), m.get("severity", "medium"), m,
                            passes, respect_protected=m["id"] not in chars.UNPROTECTED))
        missing = set(IMPLEMENTATIONS) - {r.id for r in out}
        if missing:
            raise KeyError(f"implemented but not in rules/*.json: {sorted(missing)}")
        _RULES = out
    return _RULES


def select(only=None, skip=None):
    rs = rules()
    if only:
        rs = [r for r in rs if any(r.id == o or (o.endswith("*") and r.id.startswith(o[:-1])) or r.category == o for o in only)]
    if skip:
        rs = [r for r in rs if not any(r.id == o or (o.endswith("*") and r.id.startswith(o[:-1])) or r.category == o for o in skip)]
    return rs


def check(text: str, ctx: dict | None = None, only=None, skip=None) -> list[Violation]:
    ctx = ctx or {}
    prot = protected_spans(text)
    out = []
    for r in select(only, skip):
        if skipped(r.id, ctx):
            continue
        seen = set()
        for p in r.passes:
            for e in p(text, ctx):
                if (e.start, e.end) in seen:
                    continue
                if r.respect_protected and e.end > e.start and inside((e.start, e.end), prot):
                    continue
                seen.add((e.start, e.end))
                out.append(Violation(r.id, (e.start, e.end), text[e.start:e.end], e.replacement, r.autofix, r.severity))
    out.sort(key=lambda v: (v.span[0], v.rule))
    return out


def fix(text: str, ctx: dict | None = None, only=None, skip=None) -> tuple[str, list[str]]:
    """Apply the auto-fixable rules one after another. Returns (new text, ids of the rules that changed it)."""
    ctx = ctx or {}
    fired = []
    for r in sorted(select(only, skip), key=lambda r: bool(r.meta.get("fix_last"))):
        if not r.autofix or skipped(r.id, ctx):
            continue
        for p in r.passes:
            prot = protected_spans(text)
            edits = [e for e in p(text, ctx) if e.replacement is not None and
                     not (r.respect_protected and e.end > e.start and inside((e.start, e.end), prot))]
            new = apply_edits(text, edits)
            if new != text:
                text = new
                if r.id not in fired:
                    fired.append(r.id)
    return text, fired
