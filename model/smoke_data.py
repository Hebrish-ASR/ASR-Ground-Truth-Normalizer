"""Write a tiny synthetic dataset (about 200 rows) for the pipeline smoke test of train_modal.py.

    python3 model/smoke_data.py /tmp/gtnorm-smoke
    modal-dsr run model/train_modal.py --mode smoke --data-dir /tmp/gtnorm-smoke --max-steps 60

Not training data: it proves upload, training, generation, metrics and the guard run end to end.
"""
import json
import random
import sys
from pathlib import Path

ITEMS = ["coffee", "the taxi", "a haircut", "the book", "lunch", "parking", "the ticket", "a SIM card", "the cable"]
SENT = ["The deadline is Friday.", "We pushed the fix to main.", "She is reading in the garden.",
        "Send me the link later.", "The train was late again.", "I think the model is getting better.",
        "Turn off the lights in the hall.", "He said he would call back.", "Open the settings page."]


def rows(n=200, seed=7):
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        k = i % 4
        item = rnd.choice(ITEMS)
        amt = rnd.randint(10, 400)
        if k == 0:
            out.append({"input": f"It costs {amt} shekels.", "target": f"It costs {amt} NIS.", "kind": "CUR-001"})
        elif k == 1:
            out.append({"input": f"I paid {amt} shekels for {item}.", "target": f"I paid {amt} NIS for {item}.",
                        "kind": "CUR-001"})
        elif k == 2:
            out.append({"input": f"I paid {amt} NIS for {item}.", "target": f"I paid {amt} NIS for {item}.",
                        "kind": "identity"})
        else:
            s = rnd.choice(SENT)
            out.append({"input": s, "target": s, "kind": "identity"})
        out[-1]["source"] = "smoke"
    return out


if __name__ == "__main__":
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/gtnorm-smoke")
    d.mkdir(parents=True, exist_ok=True)
    r = rows()
    for name, part in (("train", r[:160]), ("validation", r[160:200]), ("test", r[160:200])):
        (d / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in part))
    print(f"wrote {len(r)} rows to {d}")
