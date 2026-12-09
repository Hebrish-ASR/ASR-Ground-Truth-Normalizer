"""Train and evaluate a small text-normaliser model on Modal (model/TRAINING.md).

Launch from residencehome on the DSR Holdings workspace (never train on the laptop):

    modal-dsr run model/train_modal.py --mode pilot --model byt5-small
    modal-dsr run model/train_modal.py --mode pilot --model flan-t5-small
    modal-dsr run model/train_modal.py --mode pilot --model qwen3-0.6b
    modal-dsr run model/train_modal.py --mode full  --model byt5-small --epochs 3
    modal-dsr run model/train_modal.py --mode smoke --data-dir /tmp/gtnorm-smoke --max-steps 60

The local entrypoint uploads `--data-dir` (default model/data/) to the Volume `gtnorm-normaliser` under
`data/<data-tag>/`, then runs `train` on a GPU. Everything a run produces goes to `runs/<run>/` on the Volume:
`config.json`, `metrics.json`, `predictions.jsonl` (sample plus errors), `checkpoint/`. The metrics are also printed
and written locally to `model/runs/<run>.metrics.json`.

Row format (model/build_pairs.py): {"input", "target", "kind", "source"}; files pilot/train/validation/test.jsonl.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
APP_NAME = "gtnorm-normaliser"
VOL_NAME = "gtnorm-normaliser"
VOL = "/vol"

MODELS = {
    # key: (hf id, kind, default lr, default per-device batch, max source tokens, max target tokens, prefix)
    "byt5-small": ("google/byt5-small", "seq2seq", 3e-4, 16, 640, 640, ""),
    "flan-t5-small": ("google/flan-t5-small", "seq2seq", 3e-4, 32, 320, 320, "normalize: "),
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B", "causal", 2e-5, 8, 640, 320, ""),
}
QWEN_PROMPT = ("Rewrite the transcript in house style (digits, units, currency, casing, spelling). "
               "Change nothing else.\nTranscript: {x}\nRewritten: ")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "transformers==4.57.1", "accelerate==1.10.1", "sentencepiece==0.2.1",
                 "huggingface_hub>=0.34,<1.0")
    .env({"GTNORM_DATA": "/opt/gtnorm", "PYTHONPATH": "/opt/gtnorm:/opt/model", "TOKENIZERS_PARALLELISM": "false",
          "HF_HOME": f"{VOL}/hf-cache"})
    .add_local_dir(REPO / "gtnorm", "/opt/gtnorm/gtnorm", ignore=["__pycache__", "*.pyc"])
    .add_local_dir(REPO / "rules", "/opt/gtnorm/rules")
    .add_local_dir(REPO / "lexicon", "/opt/gtnorm/lexicon")
    .add_local_file(HERE / "guard.py", "/opt/model/guard.py")
)
app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


# ---------------------------------------------------------------- data
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sample(rows, n, seed=13):
    import random
    if not n or n >= len(rows):
        return rows
    return random.Random(seed).sample(rows, n)


# ---------------------------------------------------------------- metrics
def gt_ctx(row):
    return {k: row.get(k) for k in ("task", "kind", "source") if row.get(k)}


def evaluate(rows, preds):
    """Exact match overall and per kind, over-edit on identity rows, under-edit on drift rows, gtnorm re-check and
    the guard's acceptance (model/guard.py)."""
    from collections import Counter, defaultdict

    from gtnorm import check
    from guard import accept

    per_kind = defaultdict(lambda: [0, 0])
    n = len(rows)
    em = ident = ident_over = drift = drift_under = drift_fixed = 0
    out_viol_rows = adds_viol_rows = 0
    v_in = v_out = v_tgt = 0
    acc = acc_correct = guarded_em = 0
    reasons = Counter()
    details = []
    for r, p in zip(rows, preds):
        x, y = r["input"], r["target"]
        ok = p == y
        em += ok
        k = r.get("kind") or "?"
        per_kind[k][0] += ok
        per_kind[k][1] += 1
        if x == y:
            ident += 1
            ident_over += p != x
        else:
            drift += 1
            drift_under += p == x
            drift_fixed += ok
        ctx = gt_ctx(r)
        ci = Counter(v.rule for v in check(x, ctx))
        co = Counter(v.rule for v in check(p, ctx))
        ct = Counter(v.rule for v in check(y, ctx))
        v_in += sum(ci.values())
        v_out += sum(co.values())
        v_tgt += sum(ct.values())
        out_viol_rows += bool(co - ct)  # output still has (or gained) violations the target does not have
        adds_viol_rows += bool(co - ci)
        g = accept(x, p, ctx)
        reasons[g["reason"]] += 1
        final = p if g["accepted"] else x
        acc += g["accepted"]
        acc_correct += g["accepted"] and ok
        guarded_em += final == y
        details.append({"accepted": g["accepted"], "reason": g["reason"]})

    def rate(a, b):
        return round(a / b, 4) if b else None

    return {
        "rows": n,
        "exact_match": rate(em, n),
        "exact_match_per_kind": {k: {"em": rate(a, b), "rows": b} for k, (a, b) in sorted(per_kind.items())},
        "identity_rows": ident,
        "over_edit_rate": rate(ident_over, ident),
        "drift_rows": drift,
        "under_edit_rate": rate(drift_under, drift),
        "drift_exact_match": rate(drift_fixed, drift),
        "gtnorm": {
            "violations_input": v_in, "violations_output": v_out, "violations_target": v_tgt,
            "rows_output_violates_beyond_target": out_viol_rows,
            "rows_output_adds_violations": adds_viol_rows,
            "rate_output_violates_beyond_target": rate(out_viol_rows, n),
            "rate_output_adds_violations": rate(adds_viol_rows, n),
        },
        "guard": {
            "accepted": acc, "accept_rate": rate(acc, n),
            "precision_exact": rate(acc_correct, acc),
            "guarded_exact_match": rate(guarded_em, n),
            "reasons": dict(reasons.most_common()),
        },
    }, details


# ---------------------------------------------------------------- generation
def generate(model, tok, kind, rows, max_tgt, prefix, batch_size):
    import torch

    model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input"]))
    out = [None] * len(rows)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        if kind == "seq2seq":
            enc = tok([prefix + rows[i]["input"] for i in idx], return_tensors="pt", padding=True,
                      truncation=True, max_length=max_tgt).to(model.device)
            longest = int(enc["attention_mask"].sum(1).max())
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                g = model.generate(**enc, max_new_tokens=min(max_tgt, int(longest * 1.3) + 16), num_beams=1,
                                   do_sample=False)
            texts = tok.batch_decode(g, skip_special_tokens=True)
        else:
            tok.padding_side = "left"
            enc = tok([QWEN_PROMPT.format(x=rows[i]["input"]) for i in idx], return_tensors="pt", padding=True).to(
                model.device)
            longest = max(len(tok(rows[i]["input"])["input_ids"]) for i in idx)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=min(max_tgt, int(longest * 1.3) + 16), do_sample=False,
                                   eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            tok.padding_side = "right"
        for i, t in zip(idx, texts):
            out[i] = t.strip()
    return out


# ---------------------------------------------------------------- training
@app.function(gpu="L4", volumes={VOL: vol}, timeout=24 * 3600)
def train(cfg: dict) -> dict:
    import torch
    from transformers import (AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, Trainer, TrainerCallback,
                              TrainingArguments)

    t0 = time.time()
    hf_id, kind, lr0, bs0, max_src, max_tgt, prefix = MODELS[cfg["model"]]
    lr = cfg.get("lr") or lr0
    bs = cfg.get("batch_size") or bs0
    run_dir = Path(VOL) / "runs" / cfg["run"]
    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(VOL) / "data" / cfg["data_tag"]
    mode = cfg["mode"]

    train_file = "pilot.jsonl" if mode == "pilot" else "train.jsonl"  # smoke: train.jsonl + validation.jsonl
    eval_file = "test.jsonl" if mode == "full" else "validation.jsonl"
    train_rows = read_jsonl(data_dir / train_file)
    eval_rows = sample(read_jsonl(data_dir / eval_file), cfg["eval_rows"])
    n_long = sum(len(r["input"]) > cfg["max_chars"] for r in train_rows)
    train_rows = [r for r in train_rows if len(r["input"]) <= cfg["max_chars"] and len(r["target"]) <= cfg["max_chars"] + 80]
    print(f"[data] train {len(train_rows)} rows from {train_file} (dropped {n_long} over {cfg['max_chars']} chars), "
          f"eval {len(eval_rows)} from {eval_file}", flush=True)

    tok = AutoTokenizer.from_pretrained(hf_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if kind == "seq2seq":
        model = AutoModelForSeq2SeqLM.from_pretrained(hf_id)

        def enc(r):
            e = tok(prefix + r["input"], truncation=True, max_length=max_src)
            e["labels"] = tok(text_target=r["target"], truncation=True, max_length=max_tgt)["input_ids"]
            return e
        collator = DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100)
    else:
        model = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.float32)
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

        def enc(r):
            p = tok(QWEN_PROMPT.format(x=r["input"]))["input_ids"]
            t = tok(r["target"] + tok.eos_token)["input_ids"]
            ids = (p + t)[:max_src]
            return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": ([-100] * len(p) + t)[:max_src]}

        def collator(feats):
            n = max(len(f["input_ids"]) for f in feats)
            pad = tok.pad_token_id
            return {
                "input_ids": torch.tensor([f["input_ids"] + [pad] * (n - len(f["input_ids"])) for f in feats]),
                "attention_mask": torch.tensor([f["attention_mask"] + [0] * (n - len(f["attention_mask"])) for f in feats]),
                "labels": torch.tensor([f["labels"] + [-100] * (n - len(f["labels"])) for f in feats]),
            }

    train_ds = [enc(r) for r in train_rows]

    class TimeBudget(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if cfg["time_budget_min"] and time.time() - t_train > cfg["time_budget_min"] * 60:
                print(f"[train] time budget {cfg['time_budget_min']} min reached at step {state.global_step}", flush=True)
                control.should_training_stop = True

        def on_save(self, args, state, control, **kw):
            vol.commit()  # full runs: keep the epoch checkpoint if the container dies

    common = dict(
        output_dir=str(run_dir / "trainer") if mode == "full" else str(Path("/tmp/out") / cfg["run"]), per_device_train_batch_size=bs,
        gradient_accumulation_steps=cfg["grad_accum"], learning_rate=lr, num_train_epochs=cfg["epochs"],
        max_steps=cfg["max_steps"] or -1, warmup_ratio=0.05, lr_scheduler_type="linear", weight_decay=0.01,
        optim=cfg["optim"], bf16=True, logging_steps=cfg["logging_steps"], save_strategy="epoch" if mode == "full" else "no", save_total_limit=1, report_to=[],
        dataloader_num_workers=2, group_by_length=True, seed=13, remove_unused_columns=False,
    )
    if kind == "seq2seq":
        trainer = Seq2SeqTrainer(model=model, args=Seq2SeqTrainingArguments(**common), train_dataset=train_ds,
                                 data_collator=collator, processing_class=tok, callbacks=[TimeBudget()])
    else:
        trainer = Trainer(model=model, args=TrainingArguments(**common), train_dataset=train_ds,
                          data_collator=collator, processing_class=tok, callbacks=[TimeBudget()])
    t_train = time.time()
    tr = trainer.train()
    train_s = time.time() - t_train
    steps = trainer.state.global_step
    rows_seen = steps * bs * cfg["grad_accum"]
    print(f"[train] {steps} steps, {rows_seen} rows in {train_s:.0f}s ({rows_seen / max(train_s, 1):.1f} rows/s), "
          f"loss {tr.training_loss:.4f}", flush=True)

    if kind == "causal":
        model.config.use_cache = True
    t_eval = time.time()
    preds = generate(model, tok, kind, eval_rows, max_tgt, prefix, cfg["eval_batch"])
    gen_s = time.time() - t_eval
    metrics, details = evaluate(eval_rows, preds)
    metrics.update({
        "run": cfg["run"], "mode": mode, "model": hf_id, "train_file": train_file, "eval_file": eval_file,
        "train_rows": len(train_rows), "steps": steps, "rows_seen": rows_seen, "epochs_done": round(rows_seen / max(len(train_rows), 1), 3),
        "train_loss": round(tr.training_loss, 5), "train_seconds": round(train_s, 1),
        "train_rows_per_second": round(rows_seen / max(train_s, 1), 2), "generate_seconds": round(gen_s, 1),
        "total_seconds": round(time.time() - t0, 1), "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "lr": lr, "batch_size": bs,
        "optim": cfg["optim"], "date": time.strftime("%Y-%m-%d"),
    })

    ckpt = run_dir / "checkpoint"
    trainer.save_model(str(ckpt))
    tok.save_pretrained(str(ckpt))
    (run_dir / "config.json").write_text(json.dumps(cfg | {"hf_id": hf_id, "kind": kind}, indent=1))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False))
    preds_rows = [{"input": r["input"], "target": r["target"], "output": p, "kind": r.get("kind"), **d}
                  for r, p, d in zip(eval_rows, preds, details)]
    keep = preds_rows[:200] + [x for x in preds_rows[200:] if x["output"] != x["target"]][:500]
    with open(run_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for x in keep:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    vol.commit()
    print(json.dumps(metrics, indent=1, ensure_ascii=False), flush=True)
    return metrics


@app.function(volumes={VOL: vol}, timeout=3600, secrets=[modal.Secret.from_name("parakeet-finetune-hf")])
def push_to_hf(run: str, repo: str, private: bool = True):
    """Upload runs/<run>/checkpoint plus metrics.json to a Hugging Face model repo (secret HF_TOKEN)."""
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, private=private, exist_ok=True)
    d = Path(VOL) / "runs" / run
    api.upload_folder(folder_path=str(d / "checkpoint"), repo_id=repo, commit_message=f"{run}: checkpoint")
    api.upload_file(path_or_fileobj=str(d / "metrics.json"), path_in_repo="metrics.json", repo_id=repo)
    return f"https://huggingface.co/{repo}"


# ---------------------------------------------------------------- local entrypoint
@app.local_entrypoint()
def main(mode: str = "pilot", model: str = "byt5-small", data_dir: str = "", data_tag: str = "",
         epochs: float = 0.0, max_steps: int = 0, time_budget_min: float = -1.0, eval_rows: int = -1,
         lr: float = 0.0, batch_size: int = 0, grad_accum: int = 1, optim: str = "adamw_torch_fused",
         max_chars: int = 600, eval_batch: int = 0, gpu: str = "L4", run: str = "", push_hf: str = "",
         skip_upload: bool = False):
    if mode not in ("pilot", "full", "smoke"):
        raise SystemExit("--mode pilot|full|smoke")
    if model not in MODELS:
        raise SystemExit(f"--model one of {sorted(MODELS)}")
    src = Path(data_dir) if data_dir else HERE / "data"
    tag = data_tag or ("smoke" if mode == "smoke" else "main")
    need = {"pilot": ["pilot.jsonl", "validation.jsonl"], "full": ["train.jsonl", "test.jsonl"],
            "smoke": ["train.jsonl", "validation.jsonl"]}[mode]
    if not skip_upload:
        files = [f for f in ("pilot.jsonl", "train.jsonl", "validation.jsonl", "test.jsonl") if (src / f).exists()]
        missing = [f for f in need if f not in files]
        if missing:
            raise SystemExit(f"{src}: missing {missing}")
        with vol.batch_upload(force=True) as b:
            for f in files:
                b.put_file(str(src / f), f"/data/{tag}/{f}")
        print(f"[upload] {files} -> volume {VOL_NAME}:/data/{tag}/")
    defaults = {"pilot": (1.0, 10.0, 500), "full": (3.0, 0.0, 0), "smoke": (1.0, 0.0, 0)}[mode]
    cfg = {
        "mode": mode, "model": model, "data_tag": tag,
        "epochs": epochs or defaults[0], "max_steps": max_steps,
        "time_budget_min": defaults[1] if time_budget_min < 0 else time_budget_min,
        "eval_rows": defaults[2] if eval_rows < 0 else eval_rows, "lr": lr, "batch_size": batch_size,
        "grad_accum": grad_accum, "optim": optim, "max_chars": max_chars,
        "eval_batch": eval_batch or (64 if MODELS[model][1] == "seq2seq" else 32),
        "logging_steps": 10 if mode == "smoke" else 50,
        "run": run or f"{mode}-{model}-{time.strftime('%Y%m%d-%H%M%S')}",
    }
    fn = train if gpu == "L4" else train.with_options(gpu=gpu)
    metrics = fn.remote(cfg)
    out = HERE / "runs"
    out.mkdir(exist_ok=True)
    (out / f"{cfg['run']}.metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False))
    print(f"[done] {cfg['run']}: EM {metrics['exact_match']}, guarded EM {metrics['guard']['guarded_exact_match']}, "
          f"train {metrics['train_seconds']}s, total {metrics['total_seconds']}s; metrics in model/runs/")
    if push_hf:
        print(push_to_hf.remote(cfg["run"], push_hf))
