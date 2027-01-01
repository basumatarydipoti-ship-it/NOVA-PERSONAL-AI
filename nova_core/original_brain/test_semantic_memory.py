import tempfile, unittest
import torch
from pathlib import Path
from .semantic_memory import SemanticMemoryEncoder, SemanticPair, SemanticTrainingConfig

class SemanticMemoryTests(unittest.TestCase):
    def setUp(self):
        self.config=SemanticTrainingConfig(input_dim=256,embedding_dim=32,epochs=8,learning_rate=.02,seed=7)
        self.pairs=[
            SemanticPair("solar photovoltaic panels","sunlight converted into electricity",True,True,"reviewed-link"),
            SemanticPair("renewable energy farm","photovoltaic power generation",True,True,"reviewed-link"),
            SemanticPair("classical piano composition","orchestral music performance",True,True,"reviewed-link"),
            SemanticPair("solar photovoltaic panels","classical piano composition",False,True,"reviewed-negative"),
            SemanticPair("renewable energy farm","orchestral music performance",False,True,"reviewed-negative"),
        ]
    def test_deterministic_training_and_finite_losses(self):
        a=SemanticMemoryEncoder(self.config); b=SemanticMemoryEncoder(self.config)
        self.assertEqual(a.fit(self.pairs),b.fit(self.pairs))
    def test_unapproved_pair_rejected(self):
        rows=list(self.pairs); rows[0]=SemanticPair("solar","sunlight",True,False,"unreviewed")
        with self.assertRaisesRegex(ValueError,"unapproved"): SemanticMemoryEncoder(self.config).fit(rows)
    def test_both_labels_required(self):
        with self.assertRaisesRegex(ValueError,"positive and negative"): SemanticMemoryEncoder(self.config).fit(self.pairs[:1])
    def test_embeddings_are_normalized(self):
        e=SemanticMemoryEncoder(self.config); e.fit(self.pairs)
        self.assertAlmostEqual(float(e.encode("solar power").norm()),1.0,places=5)
    def test_rank_and_recall_metric(self):
        e=SemanticMemoryEncoder(self.config); e.fit(self.pairs)
        ranked=e.rank("solar photovoltaic",["piano music","photovoltaic power"])
        self.assertEqual(ranked[0][0],1)
        self.assertGreaterEqual(ranked[0][1],ranked[1][1])
        score=e.evaluate_recall_at_k(["solar photovoltaic"],["piano music","photovoltaic power"],[{1}],k=1)
        self.assertGreaterEqual(score,0); self.assertLessEqual(score,1)
    def test_batch_encoding_matches_single_encoding(self):
        e=SemanticMemoryEncoder(self.config); e.fit(self.pairs)
        batch=e.encode_many(["solar panels","piano music"])
        self.assertEqual(tuple(batch.shape),(2,self.config.embedding_dim))
        self.assertTrue(torch.allclose(batch[0],e.encode("solar panels"),atol=1e-6))

    def test_pair_scoring_preserves_order(self):
        e=SemanticMemoryEncoder(self.config); e.fit(self.pairs)
        scores=e.score_pairs([("solar panels","photovoltaic power"),("solar panels","piano music")])
        self.assertEqual(len(scores),2)
        self.assertGreaterEqual(scores[0],scores[1])

    def test_ranking_metrics_are_bounded_and_complete(self):
        e=SemanticMemoryEncoder(self.config); e.fit(self.pairs)
        metrics=e.evaluate_ranking(
            ["solar photovoltaic"],["piano music","photovoltaic power"],[{1}],k=1
        )
        self.assertEqual(set(metrics),{"recall_at_k","precision_at_k","mrr","ndcg_at_k"})
        self.assertTrue(all(0.0 <= value <= 1.0 for value in metrics.values()))
        self.assertEqual(metrics["recall_at_k"],1.0)

    def test_batch_and_ranking_inputs_are_validated(self):
        e=SemanticMemoryEncoder(self.config)
        with self.assertRaises(ValueError): e.encode_many(["solar"," "])
        with self.assertRaises(ValueError): e.evaluate_ranking(["solar"],["panel"],[set()],k=1)

    def test_precision_at_k_uses_available_candidate_count(self):
        e=SemanticMemoryEncoder(self.config); e.fit(self.pairs)
        metrics=e.evaluate_ranking(["solar photovoltaic"],["photovoltaic power"],[{0}],k=5)
        self.assertEqual(metrics["precision_at_k"],1.0)

    def test_ranking_rejects_boolean_k(self):
        e=SemanticMemoryEncoder(self.config); e.fit(self.pairs)
        with self.assertRaises(ValueError):
            e.evaluate_ranking(["solar"],["photovoltaic"],[{0}],k=True)

    def test_pair_classification_metrics_and_threshold_calibration(self):
        e=SemanticMemoryEncoder(self.config); e.fit(self.pairs)
        metrics=e.evaluate_pairs(self.pairs,threshold=0.0)
        self.assertEqual(metrics["count"],len(self.pairs))
        self.assertTrue(0.0 <= metrics["accuracy"] <= 1.0)
        calibrated=e.calibrate_threshold(self.pairs)
        self.assertGreaterEqual(calibrated["f1"],metrics["f1"])
        self.assertTrue(-1.0 <= calibrated["threshold"] <= 1.0)

    def test_pair_evaluation_requires_trained_encoder_and_approved_labels(self):
        e=SemanticMemoryEncoder(self.config)
        with self.assertRaisesRegex(ValueError,"trained"):
            e.evaluate_pairs(self.pairs)
        e.fit(self.pairs)
        pending=SemanticPair("solar","photovoltaic",True,False,"pending")
        with self.assertRaisesRegex(ValueError,"unapproved"):
            e.evaluate_pairs([pending])

    def test_checkpoint_round_trip(self):
        e=SemanticMemoryEncoder(self.config); e.fit(self.pairs)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"semantic.pt"; e.save(path); loaded=SemanticMemoryEncoder.load(path)
            self.assertAlmostEqual(e.similarity("solar panels","photovoltaic modules"),loaded.similarity("solar panels","photovoltaic modules"),places=6)
    def test_untrained_encoder_cannot_rank_candidates(self):
        e=SemanticMemoryEncoder(self.config)
        with self.assertRaisesRegex(ValueError,"trained"): e.rank("solar",["photovoltaic"])

    def test_training_state_survives_checkpoint_round_trip(self):
        e=SemanticMemoryEncoder(self.config)
        self.assertFalse(e.is_trained)
        e.fit(self.pairs)
        self.assertTrue(e.is_trained)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"trained.pt"; e.save(path)
            loaded=SemanticMemoryEncoder.load(path)
            self.assertTrue(loaded.is_trained)
            self.assertEqual(e.rank("solar photovoltaic",["piano music","photovoltaic power"]),loaded.rank("solar photovoltaic",["piano music","photovoltaic power"]))

    def test_bad_configuration_and_inputs(self):
        with self.assertRaises(ValueError): SemanticTrainingConfig(learning_rate=float("nan"))
        e=SemanticMemoryEncoder(self.config)
        with self.assertRaises(ValueError): e.encode(" ")
        with self.assertRaises(ValueError): e.rank("solar",["energy"],limit=0)

if __name__=="__main__": unittest.main()
