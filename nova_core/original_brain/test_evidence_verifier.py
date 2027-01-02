import unittest
from .evidence_verifier import verify_answer_evidence


class EvidenceVerifierTests(unittest.TestCase):
    def test_source_backed_claim_has_lexical_support(self):
        result = verify_answer_evidence(
            source_text=("A photovoltaic cell converts sunlight directly into electrical energy "
                         "through the photovoltaic effect. Shading reduces solar module output."),
            answer="A photovoltaic cell converts sunlight directly into electrical energy through the photovoltaic effect.")
        self.assertEqual(result["supported_claims"], 1)
        self.assertFalse(result["semantic_correctness_verified"])

    def test_unrelated_fabricated_claim_is_not_supported(self):
        result = verify_answer_evidence(
            source_text="A photovoltaic cell converts sunlight into electrical energy.",
            answer="The Moon is made of cheese and contains enormous underground oceans.")
        self.assertEqual(result["supported_claims"], 0)

    def test_mixed_answer_separates_claims(self):
        result = verify_answer_evidence(
            source_text="Photovoltaic cells convert sunlight into electrical energy.",
            answer=("Photovoltaic cells convert sunlight into electrical energy. "
                    "Every panel works perfectly at night without storage."))
        self.assertEqual(result["claim_count"], 2)
        self.assertEqual(result["supported_claims"], 1)
        self.assertEqual(len(result["unsupported_claims"]), 1)

    def test_empty_answer_or_source_fails_closed(self):
        result = verify_answer_evidence(source_text="", answer="")
        self.assertEqual(result["status"], "insufficient_text")

    def test_hindi_source_and_answer_token_overlap(self):
        result = verify_answer_evidence(
            source_text="सौर सेल सूर्य के प्रकाश को विद्युत ऊर्जा में बदलता है।",
            answer="सौर सेल सूर्य के प्रकाश को विद्युत ऊर्जा में बदलता है।")
        self.assertEqual(result["supported_claims"], 1)

    def test_paraphrase_limit_is_disclosed(self):
        result = verify_answer_evidence(
            source_text="Photovoltaic modules convert sunlight into electrical energy.",
            answer="Solar panels turn sunshine into usable power.")
        self.assertFalse(result["semantic_correctness_verified"])
        self.assertTrue(any("paraphrases" in item for item in result["limitations"]))


if __name__ == "__main__":
    unittest.main()
