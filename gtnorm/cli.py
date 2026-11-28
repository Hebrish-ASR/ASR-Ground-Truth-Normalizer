"""Command line: gtnorm check | fix | rules.

  gtnorm check FILE|- [--format text|jsonl|json|story] [--field target,text] [--task T|auto] [--task-field task]
               [--only ID,...] [--skip ID,...] [--summary] [--context] [--fail-on low|medium|high|never]
  gtnorm fix   FILE|- [same options] [--write]      prints a unified diff; --write rewrites FILE in place
  gtnorm rules [--json]                             the rule list (ids, titles, auto-fix or flag)
"""
from __future__ import annotations

import argparse
import collections
import difflib
import json
import re
import sys
from pathlib import Path

from . import __version__
from .core import check, fix, rules

STORY_LINE = re.compile(r"^(\d+)\. (.*)$")
SEVERITY = {"low": 0, "medium": 1, "high": 2}


def detect(path, fmt):
    if fmt != "auto":
        return fmt
    if path == "-":
        return "text"
    suf = Path(path).suffix.lower()
    return {".md": "story", ".jsonl": "jsonl", ".json": "json"}.get(suf, "text")


def pick(row, fields):
    for f in fields:
        v = row.get(f)
        if isinstance(v, str) and v.strip():
            return f, v
    return None, None


def records(path, fmt, fields, task, task_field):
    """Yield (locator, text, ctx, setter). setter(new_text) stores a fix; the caller re-serialises."""
    raw = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
    stem = None if path == "-" else Path(path).stem
    base_task = stem if task == "auto" else task
    if fmt in ("text", "story"):
        lines = raw.split("\n")
        state = {"lines": lines, "raw": raw}
        for i, line in enumerate(lines):
            if fmt == "story":
                m = STORY_LINE.match(line)
                if not m:
                    continue
                text, loc = m.group(2), {"line": i + 1, "screen": int(m.group(1))}

                def setter(new, i=i, n=m.group(1)):
                    lines[i] = f"{n}. {new}"
            else:
                if not line.strip():
                    continue
                text, loc = line, {"line": i + 1}

                def setter(new, i=i):
                    lines[i] = new
            yield loc, text, {"task": base_task}, setter, state
        return
    if fmt == "jsonl":
        lines = raw.split("\n")
        state = {"lines": lines, "raw": raw}
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            row = json.loads(line)
            f, text = pick(row, fields)
            if text is None:
                continue
            ctx = {"task": row.get(task_field) or base_task, "kind": row.get("kind") or row.get("prompt_kind"),
                   "source": row.get("source") or row.get("prompt_source")}

            def setter(new, i=i, row=row, f=f):
                row[f] = new
                lines[i] = json.dumps(row, ensure_ascii=False)
            yield {"line": i + 1, "field": f, **({"id": row["id"]} if "id" in row else {})}, text, ctx, setter, state
        return
    if fmt == "json":
        doc = json.loads(raw)
        rows = doc["prompts"] if isinstance(doc, dict) and "prompts" in doc else doc
        if not isinstance(rows, list):
            raise SystemExit(f"{path}: expected a JSON list of rows or an object with 'prompts'")
        state = {"doc": doc, "raw": raw}
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or row.get("prompt") or row.get("paragraphs"):
                continue
            f, text = pick(row, fields)
            if text is None:
                continue
            ctx = {"task": row.get(task_field) or base_task, "kind": row.get("kind"), "source": row.get("source")}

            def setter(new, row=row, f=f):
                row[f] = new
            yield {"record": i, "field": f, **({"id": row["id"]} if "id" in row else {})}, text, ctx, setter, state
        return
    raise SystemExit(f"unknown format {fmt}")


def serialise(fmt, state):
    if fmt in ("text", "story", "jsonl"):
        return "\n".join(state["lines"])
    raw = state["raw"]
    indent = None
    if raw.lstrip().startswith(("[\n", "{\n")):
        line2 = raw.split("\n", 2)[1]
        indent = len(line2) - len(line2.lstrip(" ")) or None
    return json.dumps(state["doc"], ensure_ascii=False, indent=indent) + ("\n" if raw.endswith("\n") else "")


def split(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else None


def cmd_check(a):
    total = collections.Counter()
    worst = -1
    out = sys.stdout
    for path in a.files:
        fmt = detect(path, a.format)
        for loc, text, ctx, _, _ in records(path, fmt, a.fields, a.task, a.task_field):
            for v in check(text, ctx, split(a.only), split(a.skip)):
                total[v.rule] += 1
                worst = max(worst, SEVERITY.get(v.severity, 1))
                if a.summary:
                    continue
                rec = {"file": path, **loc, **v.as_dict()}
                if a.context:
                    rec["context"] = text
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if a.summary:
        out.write(json.dumps({"violations": sum(total.values()), "by_rule": dict(total.most_common())}, ensure_ascii=False, indent=1) + "\n")
    if a.fail_on == "never":
        return 0
    return 1 if worst >= SEVERITY[a.fail_on] else 0


def cmd_fix(a):
    changed = 0
    for path in a.files:
        fmt = detect(path, a.format)
        state = None
        fired = collections.Counter()
        json_diff = []
        for loc, text, ctx, setter, st in records(path, fmt, a.fields, a.task, a.task_field):
            state = st
            new, ids = fix(text, ctx, split(a.only), split(a.skip))
            if new != text:
                setter(new)
                changed += 1
                fired.update(ids)
                json_diff.append((loc, text, new, ids))
        if state is None:
            continue
        before, after = state["raw"], serialise(fmt, state)
        if fmt == "json" and not a.write:
            for loc, old, new, ids in json_diff:  # a re-dumped JSON file would diff on formatting; show the records
                sys.stdout.write(f"@@ {path} {json.dumps(loc)} {','.join(ids)}\n-{old}\n+{new}\n")
        else:
            name = "<stdin>" if path == "-" else path
            sys.stdout.writelines(difflib.unified_diff(before.splitlines(True), after.splitlines(True), f"a/{name}", f"b/{name}"))
            if not before.endswith("\n") and before != after:
                sys.stdout.write("\n")
        if a.write and path != "-" and before != after:
            Path(path).write_text(after, encoding="utf-8")
        if fired:
            sys.stderr.write(json.dumps({"file": path, "changed": len(json_diff), "rules": dict(fired.most_common())}) + "\n")
    return 0


def cmd_rules(a):
    rs = rules()
    if a.json:
        print(json.dumps([{"id": r.id, "title": r.title, "category": r.category, "autofix": r.autofix, "severity": r.severity}
                          for r in rs], indent=1))
    else:
        for r in rs:
            print(f"{r.id:9} {'fix ' if r.autofix else 'flag'} {r.severity:6} {r.title}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gtnorm", description="Ground-truth normaliser and validator for ASR transcripts.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "fix"):
        p = sub.add_parser(name)
        p.add_argument("files", nargs="+", help="files, or - for stdin")
        p.add_argument("--format", default="auto", choices=["auto", "text", "jsonl", "json", "story"],
                       help="auto: .md story, .jsonl, .json, else one transcript per line")
        p.add_argument("--field", dest="fields", default="target,text", type=lambda s: split(s),
                       help="JSON field(s) holding the transcript, first non-empty wins (default target,text)")
        p.add_argument("--task", default=None, help="task tag for exemptions; 'auto' = the file name stem")
        p.add_argument("--task-field", default="task", help="JSON field with the task tag (default task)")
        p.add_argument("--only", help="comma list of rule ids (NUM-001, CUR-*) or categories (numbers)")
        p.add_argument("--skip", help="comma list of rule ids or categories to skip")
        if name == "check":
            p.add_argument("--summary", action="store_true", help="counts per rule instead of one line per violation")
            p.add_argument("--context", action="store_true", help="include the whole transcript in each line")
            p.add_argument("--fail-on", default="low", choices=["low", "medium", "high", "never"],
                           help="exit 1 when a violation of at least this severity is found (default low: any)")
        else:
            p.add_argument("--write", action="store_true", help="rewrite the files in place")
    p = sub.add_parser("rules")
    p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    return {"check": cmd_check, "fix": cmd_fix, "rules": cmd_rules}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
