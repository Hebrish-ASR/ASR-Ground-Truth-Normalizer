# Training data for a model-based normaliser

Pairs for a small text-to-text model that rewrites an ASR ground-truth transcript into the house style of this
rulebook and leaves conforming text, exempt text and all wording alone. This is the "Later: a model-based normaliser"
option in the top-level README. Built 2026-12-09 (approved by Daniel the same day, LLM labelling budget US$0.60).
**Data only: no model has been trained, and nothing has been uploaded.**

## Files

| Path | What | In git |
|---|---|---|
| `build_pairs.py` | the builder (stdlib only): `build`, `context`, `validate-context` | yes |
| `drift.py` | rule inversions: finds spans in a conforming text and writes them the way the rules forbid | yes |
| `context_cases.py` | the LLM prompts, generation and filter for context cases | yes |
| `data/sources/context_llm.raw.jsonl` | every item the LLM returned (1,502, 2026-12-09) | yes (paid for, not reproducible) |
| `data/sources/context_llm.jsonl` | the items kept after the filter and the hand read | yes |
| `data/{train,validation,test}.jsonl` | the splits | no (`.gitignore`, about 70 MB; rebuild with `build`) |
| `data/pilot.jsonl` | 5,000 train rows stratified by kind, for a first small run | yes |
| `data/stats.json` | counts per split and kind, what was skipped or unverifiable, examples, the commits built from | yes |

Rebuild (about 20 minutes on 4 processes, a few hundred MB of RAM; text processing only):

```bash
cd ~/repos/github/audio-dictation/ASR-Ground-Truth-Normalizer
python3 model/build_pairs.py build --workers 4          # --limit 5000 for a quick trial
```

`ASR_TRAINING` overrides the source checkout (default `~/repos/github/audio-dictation/ASR-Training`). The build is
deterministic for a given pair of checkouts (seed 20261209, hashing by source id).

## Row format

```json
{"input": "It costs 50 shekels at 7pm.", "target": "It costs 50 NIS at 7 PM.", "kind": "drift:mixed",
 "source": "task:food#812", "task": "food", "verified": "fix"}
```

- `input`, `target`: at most 600 characters. Long texts are cut at sentence ends (gold chunks at most 520, so drift
  that lengthens a span still fits).
- `task`: the capture-app task the text came from (null for the bank, Library pages and LLM rows). Exempt tasks
  (Tanach, Talmud, halacha, judaica, currency, idioms, ...; `rules/exemptions.json`) keep forms that the rules would
  change elsewhere, and the model cannot see that from the text alone. A trainer can prefix the input with the task
  (for example `task: tanach | ...`) or ignore it; the rows were built and verified with the task in gtnorm's context.
- `verified`: how the pair was checked (see below).

## Kinds

| kind | what | target | verified |
|---|---|---|---|
| `identity` | a conforming text, unchanged | = input | `identity`: gtnorm check finds no auto-fix violation and no flag other than STY-002/STY-003 |
| `identity:exempt` | a text from an exempt or not-text task (judaica, tanach, halacha, currency, idioms, filenames, ...) | = input | `identity`, checked with the task's exemptions |
| `identity:tricky` | a text with forms that look wrong but are right: idioms (`conventions.py` IDIOMS), number words in names (Twenty One Pilots, ElevenLabs, Ocean's Eleven), "pounds of", "Section 10 A", "a hundred", small number words not before a plural; plus 33 hand-written rows | = input | `identity` |
| `drift:<family>` | a conforming text with 1 to 3 spans written the forbidden way (families: currency, time, date, number, percent, unit, model-size, phone, char, lexicon; `mixed` = more than one family) | the original text | `fix`: `gtnorm.fix(input) == target` |
| `drift:lexicon-variant`, `drift:lexicon-casing` | one canonical Hebrew term written as a lexicon variant (cheshbon -> heshbon) or lower-cased (Bituach Leumi -> bituach leumi); English-word variants (`lexicon/english-collisions.json`) never used; skipped in name tasks | the original text | `flag`: gtnorm check flags exactly that span (LEX-002/LEX-003) with the target's form as the suggestion, and fix leaves it |
| `real:gtnorm-fix` | a source text that did not conform, with gtnorm's fix as the target | `gtnorm.fix(input)` | `fix` (and the target passes check) |
| `real:page-rewrite` | the real page rewrites of 2026-12-09 in ASR-Training `data/ai-books/*/normalize-2026-12-09*.json` (`pages`: old -> new; the `read` pages, already recorded, are not used) | `new` | `fix` when gtnorm reproduces it, else `page-rewrite` (the money repair of `-money.json`); the target always passes check |
| `context:<case>` / `context:<case>:keep` | LLM-labelled cases the rules can only flag: `pounds` (money £6 vs weight), `k` (16k count vs KB size vs 4K name), `degrees` (27C vs angle), `half` ("half seven" 7:30 vs a quantity), `hebrew` (chag/cham/mamash/moreh/olah vs English hag/ham/mamas/more/ola), `millions` (10M downloads vs a 135M model); `:keep` rows are unchanged | as labelled | `llm`: target passes check, change is local (at most 5 tokens), label agrees with change/no change, hand read |

Drift families come from the rules' incorrect -> fixed examples, inverted: `$5` -> `5 dollars` / `USD 5` / `US$5` /
`5$` / `five dollars`; `€3 million` -> `EUR 3 million` / `3 million euros` / `€3M` / `3 €1 million` (the garbled
form CUR-010 repairs); `40 NIS` -> `40 shekels` / `NIS 40` / `40 ILS` / `₪40` / `40NIS`; `7 PM` -> `7pm` / `7 p.m.` /
`7PM`; `March 2` -> `March 2nd`; `40%` -> `40 percent` / `40 per cent` / `forty percent`; numbers of 10 and above ->
words; two to nine before a plural -> digits; `3B` -> `3 B` / `three B` / `3b model`; `2 km` -> `2 kilometres` /
`2km`; `250 m` -> `250 metres`; `12 m2` -> `12 square metres` / `12 sqm`; `750V` -> `750 volts` / `750 V` /
`750-volt`; `2.5kW`, `5,000mAh` likewise; `27C` -> `27 degrees Celsius` / `27°C`; `200 x 160 cm` -> `200 by 160 cm` /
`200x160 cm`; `55 inch` -> `55-inch`; `054-555-0182` -> undashed or spaced; curly apostrophes, a comma as an em or en
dash or a semicolon, `&` for "and" between names, `…`, `C++`, accented letters (cafe -> café), a doubled space;
lexicon decisions (`lexicon/decisions.json`) and apply-everywhere corrections (`lexicon/manual-corrections.json`)
written in their old form (NVIDIA -> Nvidia, SITREP -> sitrep, nachon -> naxon). A drift that gtnorm does not undo
exactly is dropped and counted in `stats.json` (`unverified:<family>`, with up to five examples per family).

## Sources (ASR-Training, read-only)

- `data/bank.json` `prompts[].text` (25,510 prompts).
- `recorder/data/task-prompts/*.json`: `target` when present (the `spoken` form is never used), else `text`, else each
  of `paragraphs`. 104 task files, about 187,000 rows. Not-text tasks (filenames, web addresses, spelled-out, ...) are
  used only as `identity:exempt`.
- Library pages: numbered lines `N. text` of `data/stories/*/ch*.md` (493 books, 39,473 pages, normalised
  2026-12-09).
- Real drift: `data/ai-books/*/normalize-2026-12-09*.json` (1,201 rewritten pages).

A gold text is unique (first occurrence wins). Texts that do not conform are fixed by gtnorm when the fix leaves no
auto-fix violation and no flag (that pair is a `real:gtnorm-fix` row and the fixed text is the gold); otherwise they
are skipped. Golds with an unresolved flag (UNIT-005 "27 degrees", CUR-004 "6 pounds", NUM-004 "16k", LEX-002, ...)
are skipped too, so the identity rows never teach the model to keep a form the rules call doubtful; the context rows
teach those cases instead.

## Splits

By source document, so no sentence family is in two splits: a bank prompt id, a task row, a whole Library book (all
its pages and their real rewrites), an LLM item (split per item so every context case reaches every split; items of one call share topics, not sentences). Books that have a 2026-12-09 page rewrite go 35%
validation, 35% test, 30% train, so most real rewrites are in the eval splits; LLM items 10/10/80; everything else
3/3/94. Rows whose target text also appears in an earlier split (the same sentence in two documents) are dropped.
Caps: train 200,000 rows (not reached: the verified drift supply sets the size, about 143,000 rows), each `drift:*` kind at most 24,000 in train; validation and test 8,000 rows each plus every
real and context row. Identity rows are filled to 40% of each split's changed rows (identity:tricky and
identity:exempt first, up to a quarter of the identity budget each); validation and test have a lower identity share
because every real rewrite is kept.

## The LLM context cases

`build_pairs.py context` (run from the ASR-Training checkout under `with-secrets`, which supplies
`OPENROUTER_API_KEY`) sends 60 calls (6 cases x 10, 25 items each, varied topics) to `deepseek/deepseek-v4.1-flash`
through ASR-Training's `scripts/llm.py` (JSON mode, reasoning off, temperature 0.9); spend is logged to
ASR-Training `data/llm-usage.jsonl`, stage `gtnorm-model:context`. 2026-12-09: 1,502 raw items (plus a 50-item pilot)
for **US$0.0403 in total**. The filter dropped 70 whose target did not conform, 84 whose label disagreed with the
change, 7 duplicates; a hand read of 50 random kept items and of every changed hag/ham item dropped 6 more
(`HAND_DROPS` in `context_cases.py`: nonsense sentences, a Hebrew sense the sentence does not support).

The targets follow the rules where a rule exists (£6, 27C, 16,000, 64 KB) and the rule texts where only a flag exists
(TIME-003: "half seven" is 7:30, never 19:30). They are the LLM's labels, not gtnorm's: **assumed right, checked by
sample only**.

## Known issues (2026-12-09)

- **gtnorm TIME-001 drops a sentence-final stop**: "at 2 p.m. Knesset Speaker ..." becomes "at 2 PM Knesset Speaker
  ..." (the rule keeps the stop only at the end of the text). It is in the Library page `news-2026-12-09` ch01 #1 and
  about ten other pages ("PM It", "PM No"). Texts with `AM|PM` followed by a capitalised word (other than a time zone
  or place) or with a mid-text `p.m. X` are left out of every split until the rule is fixed.
- Some 2026-12-09 page rewrites still fail check (their targets predate today's unit rules); they are skipped
  (`skip:page-rewrite-target-not-conforming`).
- Built on gtnorm v0.2.0 (commit 1625f33, with UNIT-006/007/008 and CUR-010); `stats.json` records the commits of
  both checkouts. Rebuild after a rule change.
- Number drift is the least verifiable family: gtnorm does not undo a worded number after a label, next to another
  number, in a name or at a sentence start (`figure eight`, `CIFAR-one hundred`, `In May 2013 four peacekeepers`), so
  those inversions are dropped (`unverified:number*` in `stats.json`). That is by design: the model learns only the
  inversions the rules confirm.
