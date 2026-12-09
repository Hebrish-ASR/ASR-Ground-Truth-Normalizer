# Training the model-based normaliser

The "Later: a model-based normaliser" option of the README, approved by Daniel on 2026-12-09: a small text-to-text
model that rewrites a transcript into house style, trained on pairs from `model/build_pairs.py`
(`model/data/{pilot,train,validation,test}.jsonl`, rows `{"input","target","kind","source"}`). `gtnorm` stays the
source of truth: every model output passes `model/guard.py` before it may replace the input.

| File | What |
|---|---|
| `model/train_modal.py` | Modal app `gtnorm-normaliser`: upload data, train, generate, score, save |
| `model/guard.py` | `accept(input, output, ctx=None)` and `guarded(...)`: the acceptance rule (stdlib + gtnorm, runs locally) |
| `model/smoke_data.py` | 200-row synthetic set for the pipeline smoke test (not training data) |
| `model/runs/<run>.metrics.json` | local copy of each run's metrics, written by the entrypoint |

## Where it runs

Never on the laptop (no torch there, no local training). Workspace `dsrhmodeltraining`, launched on residencehome with
`modal-dsr` (plugin `cloud-gpu`; token only in Infisical `gateway/prod`, see the training repo's `docs/training.md`,
"DSR Holdings workspace"). `modal-dsr` is in `~/.local/bin`, which a non-login `ssh residencehome '...'` does not put
on `PATH`: prefix `export PATH=$HOME/.local/bin:$PATH;`. The repo is not cloned on residencehome; the runs so far
used an rsync of the working tree:

```bash
rsync -a --delete --exclude .git --exclude __pycache__ ./ residencehome:scratch/gtnorm-train/
ssh residencehome 'export PATH=$HOME/.local/bin:$PATH; cd ~/scratch/gtnorm-train && modal-dsr run model/train_modal.py --mode pilot --model byt5-small'
```

The image copies `gtnorm/`, `rules/` and `lexicon/` from the checkout that launches it (`GTNORM_DATA=/opt/gtnorm`),
so the re-check uses the rulebook as it stands at launch. Volume `gtnorm-normaliser`: `data/<tag>/*.jsonl` (uploaded
by every launch unless `--skip-upload`), `runs/<run>/{config.json,metrics.json,predictions.jsonl,checkpoint/}`,
`hf-cache/` (base weights).

## Launch commands

```bash
modal-dsr run model/train_modal.py --mode pilot --model byt5-small      # main pick
modal-dsr run model/train_modal.py --mode pilot --model flan-t5-small
modal-dsr run model/train_modal.py --mode pilot --model qwen3-0.6b
modal-dsr run model/train_modal.py --mode full  --model byt5-small --epochs 3
modal-dsr run model/train_modal.py --mode smoke --data-dir /tmp/gtnorm-smoke --max-steps 60
```

- `pilot`: trains on `pilot.jsonl` for 1 epoch or a 10-minute training budget (`--time-budget-min`), whichever comes
  first; evaluates on a seeded sample of 500 `validation.jsonl` rows (`--eval-rows`).
- `full`: trains on `train.jsonl` for `--epochs` (default 3, no time budget unless given); evaluates on all of
  `test.jsonl` (`--eval-rows N` to sample).
- `smoke`: trains on `train.jsonl`, evaluates on all of `validation.jsonl`, from `--data-dir`, data tag `smoke`.
- Other flags: `--lr`, `--batch-size`, `--grad-accum`, `--optim` (default `adamw_torch_fused`; `adafactor` for the
  T5 recipe), `--max-steps`, `--max-chars` (600; longer training rows are dropped), `--gpu A10G`, `--run NAME`,
  `--data-tag`, `--push-hf <repo>` (uploads checkpoint and metrics, private, Modal secret `parakeet-finetune-hf`;
  not used yet).

## Candidates and hyperparameters

| Key | Model | Type | LR (AdamW) | Batch | Max tokens src/tgt |
|---|---|---|---|---|---|
| `byt5-small` | `google/byt5-small` (300M) | seq2seq, bytes | 3e-4 | 16 | 640 / 640 |
| `flan-t5-small` | `google/flan-t5-small` (77M) | seq2seq, SentencePiece, prefix `normalize: ` | 3e-4 | 32 | 320 / 320 |
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B` | causal LM, prompt then target, loss on target only, gradient checkpointing | 2e-5 | 8 | 640 / 320 new |

Choices: linear schedule with 5% warmup, weight decay 0.01, bf16 mixed precision (fp32 master weights; T5 in fp16
overflows, bf16 does not), greedy decoding. For T5-family models the HF docs give 1e-4 to 3e-4 with AdamW, or 1e-3
with Adafactor (constant); ByT5 fine-tunes for text normalisation commonly use the top of that range, so 3e-4 is the
default and `--optim adafactor --lr 1e-3` the alternative. A 0.6B causal LM full fine-tune sits at 1e-5 to 5e-5.
ByT5 sees bytes: 600 characters is about 600 to 640 tokens (non-ASCII characters are 2 to 3 bytes), so ByT5 is the
slowest per row. flan-t5's SentencePiece vocabulary has no token for some characters (`{`, `<`, `~`, some symbols),
which caps its exact match on rows that use them (assumed, check in the pilot's error sample).

## Metrics (`metrics.json`)

- `exact_match`, `exact_match_per_kind` (by the row's `kind`).
- `over_edit_rate`: identity rows (input == target) where the output differs.
- `under_edit_rate`: drift rows (input != target) where the output equals the input; `drift_exact_match` alongside.
- `gtnorm`: total violations in inputs, outputs and targets (with the row's `task`/`kind`/`source` as context for
  exemptions); `rows_output_violates_beyond_target` (output has a rule-id count the target does not) and
  `rows_output_adds_violations` (output has a rule-id count the input does not).
- `guard`: `accept_rate`, `precision_exact` (accepted outputs that equal the target), `guarded_exact_match` (exact
  match of the deployable pipeline: the output where accepted, else the input) and the rejection `reasons`.
- Run facts: steps, rows seen, epochs done, train loss, seconds, rows per second, generation seconds, GPU, peak memory.

`predictions.jsonl` keeps the first 200 eval rows plus up to 500 more wrong ones, with the guard's verdict.

## The guard

`model/guard.py`, `accept(input, output, ctx=None)` returns `{"accepted", "reason", "violations_in",
"violations_out", "hunks"}`; `guarded()` returns the text to keep. Accepted only if all hold:

1. The output is not empty and differs from the input (`no_change` otherwise; the input stands either way).
2. No rule id has more gtnorm violations in the output than in the input (`adds_violations:<ids>`).
3. Total violations go down, unless every hunk is formatting-only (`no_violation_removed`).
4. Every changed hunk of a word-level diff (punctuation split off) is justified (`unjustified_edit` otherwise):
   - by gtnorm: the hunk overlaps a violation span of the input and is at most that span plus 20 characters long;
     the words it adds are in the input hunk or the violation's suggestion (for a flag with no suggestion, a word at
     least 0.75 similar to an input word: romanization variants); the numbers it states are in the input hunk or the
     suggestion; or
   - as formatting-only: after lowercasing and dropping number words, unit words and abbreviations, currency words and
     codes, and letters glued to a digit (`1st`, `5km`, `3B`, `7pm`), the words are the same on both sides, and so
     are the numbers stated (`numbers()` reads "fifty million" and "50 million" as 50000000, "5,000" as 5000,
     "3B" as 3e9, "zero point six" as 0.6, "seven thirty" as 7 and 30 like "7:30").

So digits, symbols, punctuation, case and spacing may change freely as long as the values survive; ordinary words
change only where a gtnorm violation sits. Known limits (assumed, not measured): a casing-only change to a word is
always accepted as formatting (that is where a model should beat the lexicon, but it can also lower-case a name);
"half seven" to "7:30" is rejected (values differ, TIME-003 has no suggestion), which is the conservative side.

Checked on hand cases 2026-12-09: `50 shekels -> 50 NIS` accepted; `-> 50 NIS today` and `-> 60 NIS` rejected;
`three dollars -> $3` accepted, `-> $4` rejected; `five thousand units -> 5,000 units` accepted, `-> 6,000` rejected;
`deepgram -> Deepgram` accepted (formatting); `He -> She` rejected; dropping a final period rejected (adds STY-003).

## Runs

<!-- one line per run: date, run, model, data, result, cost -->
- 2026-12-09, `smoke-byt5-20261209`, byt5-small, `model/smoke_data.py` (160 train / 40 eval), 60 steps, L4: pipeline
  runs end to end (upload, train 14 s at 69.7 rows/s on ~30-char rows, generate, metrics, guard, save). EM 0.775,
  drift EM 1.0, over-edit 0.45 (undertrained: it cut the start off identity sentences, "Send me the link later." ->
  "Ink later."), guard rejected all 9 bad outputs, guarded EM 1.0; peak 5.6 GB. Cost from `modal-dsr billing report`
  (confirmed): US$0.015 (L4 $0.011, CPU $0.003, image build included in the hour bucket).

## Cost estimates (inferred, 2026-12-09)

L4 at about US$0.80/h. Smoke throughput (69.7 rows/s, batch 16) was on ~30-character rows; real rows are longer, so
ByT5 is assumed at 20 to 35 rows/s. Pilot (5k rows, 1 epoch or 10 min, 500 eval rows, ~2 min start-up and image):
byt5-small about US$0.08 to 0.12, flan-t5-small about US$0.05, qwen3-0.6b about US$0.15 to 0.20 (likely hits the
10-minute budget). Full on ~200k rows: byt5-small about US$1.5 to 2.5 per epoch (2 to 3 h), so 3 epochs about
US$5 to 7, above the US$5 per-task ceiling: needs Daniel's yes, or 1 to 2 epochs. Read the pilot's
`train_rows_per_second` and rescale before asking. Full runs save an epoch checkpoint to `runs/<run>/trainer/`.
