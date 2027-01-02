import unittest

from nova_core.original_brain.curriculum_quality import audit_curriculum_records


def balanced_records():
    rows = []
    for domain in ("math", "coding"):
        for language in ("en", "hi"):
            for split in ("train", "validation", "eval"):
                rows.append({
                    "domain": domain,
                    "language": language,
                    "split": split,
                    "source_lesson_id": f"{domain}-{language}-{split}",
                    "approved_for_training": True,
                    "prompt": f"Explain a useful {domain} concept in {language}.",
                    "response": "A clear explanation with enough detail to teach the idea correctly.",
                })
    return rows


class CurriculumQualityTests(unittest.TestCase):
    def test_balanced_domain_language_splits_pass(self):
        report = audit_curriculum_records(balanced_records())
        self.assertTrue(report["passed"])
        self.assertEqual(report["summary"]["lesson_group_count"], 12)
        self.assertEqual(report["summary"]["error_count"], 0)

    def test_missing_domain_language_split_fails(self):
        rows = [r for r in balanced_records()
                if not (r["domain"] == "coding" and r["language"] == "hi" and r["split"] == "eval")]
        report = audit_curriculum_records(rows)
        self.assertFalse(report["passed"])
        self.assertIn("missing_domain_language_split", {f["code"] for f in report["findings"]})

    def test_lesson_group_cannot_cross_splits(self):
        rows = balanced_records()
        duplicate = dict(rows[0])
        duplicate["split"] = "eval"
        rows.append(duplicate)
        report = audit_curriculum_records(rows)
        self.assertFalse(report["passed"])
        self.assertIn("lesson_group_leakage", {f["code"] for f in report["findings"]})

    def test_unfinished_prompt_is_flagged(self):
        rows = balanced_records()
        rows[0]["prompt"] = "Explain the relationship between these variables,"
        report = audit_curriculum_records(rows)
        self.assertFalse(report["passed"])
        self.assertIn("unfinished_prompt", {f["code"] for f in report["findings"]})

    def test_short_answer_is_warning_not_automatic_failure(self):
        rows = balanced_records()
        rows[0]["response"] = "P = 6 kW."
        report = audit_curriculum_records(rows)
        self.assertTrue(report["passed"])
        self.assertIn("short_response_review", {f["code"] for f in report["findings"]})


if __name__ == "__main__":
    unittest.main()
