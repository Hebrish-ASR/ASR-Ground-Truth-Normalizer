"""Every rule's own examples in rules/*.json are tests: incorrect examples are caught (and fixed to `fixed` when given),
correct examples are not flagged by that rule."""
import unittest

from gtnorm import check, fix, rules
from gtnorm.engine import load_meta


class RuleExamples(unittest.TestCase):
    def test_every_rule_has_examples(self):
        for m in load_meta():
            with self.subTest(rule=m["id"]):
                self.assertTrue(m.get("correct"), "no correct example")
                self.assertTrue(m.get("incorrect"), "no incorrect example")
                self.assertTrue(m.get("source"), "no source")
                if m["autofix"]:
                    self.assertTrue(any("fixed" in x for x in m["incorrect"]), "auto-fix rule without a fixed example")

    def test_incorrect_examples_are_caught(self):
        for m in load_meta():
            for ex in m["incorrect"]:
                with self.subTest(rule=m["id"], text=ex["text"]):
                    found = check(ex["text"], only=[m["id"]])
                    self.assertTrue(found, f"{m['id']} did not flag: {ex['text']}")

    def test_fixed_examples(self):
        for m in load_meta():
            for ex in m["incorrect"]:
                if "fixed" not in ex:
                    continue
                with self.subTest(rule=m["id"], text=ex["text"]):
                    new, _ = fix(ex["text"], only=[m["id"], "CHR-013"])
                    self.assertEqual(new, ex["fixed"])

    def test_correct_examples_pass(self):
        for m in load_meta():
            for text in m["correct"]:
                with self.subTest(rule=m["id"], text=text):
                    self.assertEqual([v.as_dict() for v in check(text, only=[m["id"]])], [])

    def test_flag_rules_never_change_text(self):
        flags = [r.id for r in rules() if not r.autofix]
        for m in load_meta():
            for ex in m["incorrect"]:
                with self.subTest(text=ex["text"]):
                    self.assertEqual(fix(ex["text"], only=flags)[0], ex["text"])


if __name__ == "__main__":
    unittest.main()
