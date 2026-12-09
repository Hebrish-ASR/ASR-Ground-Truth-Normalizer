"""Whole-pipeline regressions: cases that went wrong in the training repo before (scripts/patch_ground_truth.py CASES,
docs/dataset.md 'Contradiction check' and 'Transcript normalization'), run through every rule at once."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from gtnorm import check, fix
from gtnorm.cli import main

# (text, expected after `fix` with every rule; None = unchanged). From patch_ground_truth.py CASES (2026-11-23/26).
PATCH_CASES = [
    ("The moreh asked the class.", None), ("Scraper bots hammered the blog.", None), ("Go to the cheder madregot.", None),
    ("Trellis 2 gave me a clean mesh.", None), ("An N plus 1 query.", None), ("Use the one million token context.", None),
    ("Keep snapcraft.yaml in sync.", None), ("Launch rofi-wayland.", None), ("Run huggingface-cli.", None),
    ("It is at huggingface.co/nvidia/parakeet.", None), ("Learn Tosafot Yom Tov.", None), ("A USB Type-C cable.", None),
    ("Before Yom Tov starts.", "Before yom tov starts."), ("Yom Tov is in.", "Yom tov is in."),
    ("The Rosh yeshiva said so.", "The rosh yeshiva said so."), ("An Nvidia GPU.", "An NVIDIA GPU."), ("An nvidia GPU.", "An NVIDIA GPU."),
    ("Wait 3 minutes.", "Wait three minutes."), ("Wake me at 7pm.", "Wake me at 7 PM."), ("It costs 50 shekels.", "It costs 50 NIS."),
    ("I found a 50 shekel note.", None), ("Two 10 shekel coins.", None), ("On Prof Yom Tov Asis Street.", None),
    ("Our batei knesset are full.", None), ("Open package dot json.", None), ("Rate it one to ten in the morning.", None),
    ("It starts at 3 p.m.", "It starts at 3 PM."), ("At 60 kilometres per hour.", "At 60 km/h."), ("I ordered 5 pounds of rice.", None),
    ("It is 5 kilometers away.", "It is 5 km away."),
]

# Real sentences from the docs and the Library (data/stories, data/manual/numeric.txt), with the expected full fix.
DOC_CASES = [
    ("The government invested $2M in the programme, but I read million.", "The government invested $2 million in the programme, but I read million."),
    ("We trained a three B model on it.", "We trained a 3B model on it."),
    ("Please keep the sitreps short and focused.", "Please keep the SITREPs short and focused."),
    ("The arnona went up to 1,240 NIS for two months, which is about 6% more than last year.", None),
    ("The new card has 32 GB of memory, which should be plenty to fine-tune the 0.6B model.", None),
    ("My laptop has 16 GB of RAM and a 1 TB drive, so it can't really run the 70B models.", None),
    ("about twenty minutes late", "about 20 minutes late"),
    ("We'll meet at eight tonight.", "We'll meet at 8 tonight."),
    ("It went up 11 percent.", "It went up 11%."),
    ("A trip to Yerushalayim — finally.", "A trip to Yerushalayim, finally."),
    ("Rami Levy had chicken breast at 34.90 NIS a kilo, so I bought two kilos.", None),
    ("It was under fifty shekels.", "It was under 50 NIS."),
    ("It was 27 degrees Celsius.", "It was 27C."),
]


class PatchCases(unittest.TestCase):
    def test_patch_cases(self):
        for text, want in PATCH_CASES + DOC_CASES:
            with self.subTest(text=text):
                self.assertEqual(fix(text)[0], want or text)

    def test_fix_is_idempotent(self):
        for text, _ in PATCH_CASES + DOC_CASES:
            once = fix(text)[0]
            with self.subTest(text=text):
                self.assertEqual(fix(once)[0], once)

    def test_word_boundaries_not_substrings(self):
        # CLAUDE.md: match terms by word boundary, never by substring (English-Hebrew-Mixed-Sentences got labels wrong that way)
        self.assertEqual(check("The apiary and the dockerfile-like mcpserver.", only=["LEX-001"]), [])
        self.assertEqual(check("I want more coffee and some ham.", only=["LEX-002"]), [])
        self.assertTrue(check("I want the heshbonit.", only=["LEX-002"]))

    def test_protected_spans(self):
        self.assertEqual(fix("See https://example.com/7pm and nvidia.json")[0], "See https://example.com/7pm and nvidia.json")
        self.assertEqual(check("Email sam@example.com", only=["LEX-*", "NUM-*", "TIME-*"]), [])

    def test_exemptions(self):
        self.assertEqual(fix("It costs twenty dollars.", {"task": "currency"})[0], "It costs twenty dollars.")
        self.assertEqual(fix("Wait 3 minutes.", {"task": "tanach"})[0], "Wait 3 minutes.")
        self.assertEqual(fix("Wake me at 7pm.", {"task": "tanach"})[0], "Wake me at 7 PM.")  # AM/PM still applies
        self.assertEqual(fix("An Nvidia GPU; 20 shekels.", {"task": "october-7"})[0], "An Nvidia GPU, 20 shekels.")  # chars only
        self.assertEqual(fix("The Rosh yeshiva and the kupat holim.", {"task": "israeli-names"})[0], "The rosh yeshiva and the kupat holim.")

    def test_book_normalize_parity(self):
        # ASR-Training scripts/book_normalize.py (2026-12-09): electrical units, garbled money, currency codes and words
        cases = [
            ("The tram runs on 750 volts.", "The tram runs on 750V."), ("Twelve volts is plenty.", None),
            ("Use a 12 volts and a 2.5 kilowatts unit.", "Use a 12V and a 2.5kW unit."), ("A 100 amp hour pack.", "A 100Ah pack."),
            ("It draws 500 milliamps at 2 kilovolts.", "It draws 500mA at 2kV."), ("A 1,500 volt-amp UPS.", "A 1,500VA UPS."),
            ("Three speakers and one amp.", None), ("It runs on three point three volts.", "It runs on 3.3V."),
            ("I have a Raspberry Pi Zero 2 W.", None), ("See Section 10 A.", None), ("Turn up the amp.", None),
            ("They raised 42 million euros.", "They raised €42 million."), ("It fell 15 $1 million.", "It fell $15 million."),
            ("It cost 725 $1,000.", "It cost $725,000."), ("It cost 130 1 million NIS.", "It cost 130 million NIS."),
            ("We spent 200 dollars.", "We spent $200."), ("It cost 200 Canadian dollars.", None),
            ("Pay NIS 40, ILS 40, ₪40 or 40 ILS.", "Pay 40 NIS, 40 NIS, 40 NIS or 40 NIS."),
            ("Buy 5 pounds of rice.", None), ("A stick of 8 gigabytes or more.", "A stick of 8 GB or more."),
            ("It bought 25 F 15IA jets.", None), ("A 3 metre wall and 12 square metres.", "A 3 m wall and 12 m2."),
            ("From two metres away.", "From 2 m away."), ("A 55-inch TV and a quarter-inch bit.", "A 55 inch TV and a 1/4 inch bit."), ("USD 5.36 billion and 5 USD.", "$5.36 billion and $5."),
        ]
        for text, want in cases:
            with self.subTest(text=text):
                self.assertEqual(fix(text)[0], want or text)
        # check mode runs CUR-006 on the original text: it must not suggest the old "42 €1 million"
        self.assertEqual(check("They raised 42 million euros.", only=["CUR-006"]), [])

    def test_sentence_start_capital_kept(self):
        self.assertEqual(fix("3 files were lost.")[0], "Three files were lost.")
        self.assertEqual(fix("Rosh yeshiva Cohen spoke.")[0], "Rosh yeshiva Cohen spoke.")

    def test_check_output_shape(self):
        v = check("It costs 50 shekels.")[0].as_dict()
        self.assertEqual(set(v), {"rule", "span", "text", "suggestion", "autofix", "severity"})
        self.assertEqual(v["rule"], "CUR-001")
        self.assertEqual("It costs 50 shekels."[v["span"][0]:v["span"][1]], v["text"])


class Cli(unittest.TestCase):
    def run_cli(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(list(args))
        return code, buf.getvalue()

    def test_story_format(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ch01.md"
            p.write_text("# Title\n\nKind: tech\n\n1. We trained a three B model.\n2. All good.\n")
            code, out = self.run_cli("check", str(p))
            rows = [json.loads(x) for x in out.splitlines()]
            self.assertEqual(code, 1)
            self.assertEqual([(r["rule"], r["line"], r["screen"]) for r in rows], [("NUM-006", 5, 1)])
            code, out = self.run_cli("fix", str(p), "--write")
            self.assertIn("+1. We trained a 3B model.", out)
            self.assertEqual(p.read_text(), "# Title\n\nKind: tech\n\n1. We trained a 3B model.\n2. All good.\n")

    def test_jsonl_and_json_formats(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rows.jsonl"
            p.write_text(json.dumps({"id": "a", "text": "It costs 50 shekels.", "task": "general"}) + "\n" +
                         json.dumps({"id": "b", "text": "It costs 50 shekels.", "task": "currency"}) + "\n")
            _, out = self.run_cli("check", str(p), "--field", "text")
            self.assertEqual([json.loads(x)["id"] for x in out.splitlines()], ["a"])
            q = Path(d) / "currency.json"
            q.write_text(json.dumps([{"spoken": "fifty shekels", "target": "50 shekels."}, {"text": "Fine."}], indent=1) + "\n")
            _, out = self.run_cli("check", str(q), "--task", "auto")
            self.assertEqual(out, "")  # currency task exempt from CUR rules; target field read before text
            _, out = self.run_cli("check", str(q))
            self.assertEqual([json.loads(x)["rule"] for x in out.splitlines()], ["CUR-001"])

    def test_summary_and_fail_on(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.txt"
            p.write_text("Okay, send it\n")
            code, out = self.run_cli("check", str(p), "--summary", "--fail-on", "high")
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["by_rule"], {"STY-003": 1})


if __name__ == "__main__":
    unittest.main()
