#!/usr/bin/env python3
"""Ground-truth decisions in Argilla: push a round of sentence pairs, pull the answers back.

Each record is one sentence written two ways (A and B) with its topic and context. The annotator picks A, B, either or
neither, and may write the correct form. Answers are per example, so they are labelled data for a rule set or a
normalisation model, not blanket rules (owner, 2026-11-28: "the answer is example by example").

Server: a private Argilla 2.8 Space on Hugging Face (the owner's account), reached with the owner's Argilla API key and
an HF token for the private Space:
  ARGILLA_API_URL (default https://danielrosehill-ground-truth-annotation.hf.space), ARGILLA_API_KEY, HF_TOKEN.

  with-secrets uv run --no-project --with argilla --with requests python annotate/argilla_rounds.py push decisions/2026-11-28-round2-pairs.json --dataset round-2
  with-secrets uv run --no-project --with argilla --with requests python annotate/argilla_rounds.py pull --dataset round-2 --out decisions/2026-11-28-round2-answers.json
  with-secrets uv run --no-project --with argilla --with requests python annotate/argilla_rounds.py status

Pairs file: {"title": ..., "groups": [{"name": topic, "items": [{"id", "label": context, "a", "b"}]}]} (the pair-pick form
format, so the same files work in both). The free Space has no persistent storage: pull after every session; the pulled
JSON in decisions/ is the record.
"""
import argparse, json, os, sys
from pathlib import Path

import argilla as rg

URL = os.environ.get("ARGILLA_API_URL", "https://danielrosehill-ground-truth-annotation.hf.space")
WORKSPACE = "ground-truth"
GUIDE = """Each card is one sentence written two ways. Pick the way the transcript should be written **in this sentence**:
A, B, either (both fine) or neither (write the right form). Judge example by example; there is no blanket rule."""


def client():
    return rg.Argilla(api_url=URL, api_key=os.environ["ARGILLA_API_KEY"],
                      headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"})


def settings():
    return rg.Settings(
        guidelines=GUIDE,
        fields=[rg.TextField(name="a", title="A", use_markdown=False), rg.TextField(name="b", title="B", use_markdown=False),
                rg.TextField(name="context", title="Topic and context", use_markdown=False)],
        questions=[rg.LabelQuestion(name="pick", title="Which way?", labels={"A": "A", "B": "B", "either": "Either is fine", "neither": "Neither"}),
                   rg.TextQuestion(name="correct", title="If neither: how it should be written (or a note)", required=False)],
        metadata=[rg.TermsMetadataProperty(name="topic", title="Topic")],
        allow_extra_metadata=True,
    )


def push(a):
    c = client()
    ws = c.workspaces(WORKSPACE) or rg.Workspace(name=WORKSPACE).create()
    if not any(u.username == c.me.username for u in ws.users):
        ws.add_user(c.me.username)
    ds = c.datasets(a.dataset, workspace=WORKSPACE)
    if ds is None:
        ds = rg.Dataset(name=a.dataset, workspace=WORKSPACE, settings=settings()).create()
    pairs = json.loads(Path(a.pairs).read_text())
    recs = [rg.Record(id=str(it["id"]).replace("#", "-").replace(":", "-"),
                      fields={"a": it["a"], "b": it["b"], "context": f"{g['name']}: {it.get('label', '')}"},
                      metadata={"topic": g["name"], "pair_id": it["id"]})
            for g in pairs["groups"] for it in g["items"]]
    ds.records.log(recs)
    print(json.dumps({"dataset": a.dataset, "records": len(recs), "url": URL}))


def pull(a):
    ds = client().datasets(a.dataset, workspace=WORKSPACE)
    out = []
    for r in ds.records(with_responses=True):
        resp = {q: [x.value for x in r.responses[q]] if r.responses[q] else [] for q in ("pick", "correct")} if r.responses else {}
        out.append({"id": r.metadata.get("pair_id", r.id), "topic": r.metadata.get("topic"), "a": r.fields["a"], "b": r.fields["b"],
                    "pick": (resp.get("pick") or [None])[0], "correct": (resp.get("correct") or [None])[0]})
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"dataset": a.dataset, "records": len(out), "answered": sum(1 for x in out if x["pick"]), "out": a.out}))


def status(a):
    c = client()
    ws = c.workspaces(WORKSPACE)
    print(json.dumps({"url": URL, "me": c.me.username, "datasets": [d.name for d in (ws.datasets if ws else [])]}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("push"); s.add_argument("pairs"); s.add_argument("--dataset", required=True)
    s = sub.add_parser("pull"); s.add_argument("--dataset", required=True); s.add_argument("--out", required=True)
    sub.add_parser("status")
    a = ap.parse_args()
    {"push": push, "pull": pull, "status": status}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
