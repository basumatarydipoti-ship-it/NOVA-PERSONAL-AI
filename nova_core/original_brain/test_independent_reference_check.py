import unittest
from .independent_reference_check import verify_against_independent_sources


class IndependentReferenceCheckTests(unittest.TestCase):
    def test_requires_two_distinct_https_domains_for_corroboration(self):
        answer = "Photovoltaic cells convert sunlight into electrical energy."
        sources = [
            {"title": "One", "source_url": "https://alpha.example/a",
             "text": "Photovoltaic cells convert sunlight into electrical energy."},
            {"title": "Copied mirror", "source_url": "https://www.alpha.example/mirror",
             "text": "Photovoltaic cells convert sunlight into electrical energy."},
            {"title": "Two", "source_url": "https://beta.example/b",
             "text": "Photovoltaic cells convert sunlight into electrical energy."},
        ]
        result = verify_against_independent_sources(answer=answer, sources=sources)
        self.assertEqual(result["unique_https_domains_checked"], 2)
        self.assertEqual(result["lexically_corroborated_claims"], 1)
        self.assertFalse(result["semantic_correctness_verified"])

    def test_one_domain_is_not_independent_corroboration(self):
        result = verify_against_independent_sources(
            answer="Photovoltaic cells convert sunlight into electrical energy.",
            sources=[{"source_url": "https://one.example/a",
                      "text": "Photovoltaic cells convert sunlight into electrical energy."}],
        )
        self.assertEqual(result["status"], "insufficient_independent_overlap")
        self.assertEqual(result["lexically_corroborated_claims"], 0)

    def test_unrelated_second_source_does_not_corroborate(self):
        result = verify_against_independent_sources(
            answer="Photovoltaic cells convert sunlight into electrical energy.",
            sources=[
                {"source_url": "https://one.example/a",
                 "text": "Photovoltaic cells convert sunlight into electrical energy."},
                {"source_url": "https://two.example/b",
                 "text": "Wind turbines convert moving air into mechanical energy."},
            ],
        )
        self.assertEqual(result["lexically_corroborated_claims"], 0)

    def test_invalid_http_sources_are_ignored(self):
        result = verify_against_independent_sources(
            answer="Photovoltaic cells convert sunlight into electrical energy.",
            sources=[
                {"source_url": "http://one.example/a",
                 "text": "Photovoltaic cells convert sunlight into electrical energy."},
                {"source_url": "not-a-url",
                 "text": "Photovoltaic cells convert sunlight into electrical energy."},
            ],
        )
        self.assertEqual(result["unique_https_domains_checked"], 0)

    def test_empty_source_set_keeps_answer_claim_unverified(self):
        result = verify_against_independent_sources(
            answer="Photovoltaic cells convert sunlight into electrical energy.",
            sources=[],
        )
        self.assertEqual(result["claim_count"], 1)
        self.assertEqual(result["status"], "insufficient_independent_overlap")


if __name__ == "__main__":
    unittest.main()
