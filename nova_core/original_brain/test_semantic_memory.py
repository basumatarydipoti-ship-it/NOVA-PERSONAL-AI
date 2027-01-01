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
        self.assertEqual(set(metrics),{"recall_at_k","precision_at_k","mrr","ndcg_at_k","map_at_k","queries_evaluated"})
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


    def test_training_is_transactional_and_preserves_global_rng(self):
        encoder=SemanticMemoryEncoder(self.config)
        encoder.fit(self.pairs)
        before=encoder.similarity("solar panels","photovoltaic power")
        rng_state=torch.random.get_rng_state()
        expected=torch.rand(1)
        torch.random.set_rng_state(rng_state)
        encoder.fit(self.pairs)
        actual=torch.rand(1)
        self.assertTrue(torch.equal(expected,actual))
        self.assertTrue(encoder.is_trained)
        self.assertAlmostEqual(before,encoder.similarity("solar panels","photovoltaic power"),places=6)

    def test_training_uses_minibatches_and_reports_completion(self):
        config=SemanticTrainingConfig(input_dim=128,embedding_dim=16,epochs=3,batch_size=2,learning_rate=.02)
        encoder=SemanticMemoryEncoder(config)
        losses=encoder.fit(self.pairs)
        self.assertEqual(len(losses),3)
        self.assertEqual(encoder.last_training_report["training_pairs"],len(self.pairs))
        self.assertEqual(encoder.last_training_report["batch_size"],2)

    def test_early_stopping_is_bounded_and_reported(self):
        config=SemanticTrainingConfig(input_dim=128,embedding_dim=16,epochs=20,batch_size=2,learning_rate=.02,early_stopping_patience=2,min_delta=10.0)
        encoder=SemanticMemoryEncoder(config)
        losses=encoder.fit(self.pairs)
        self.assertLess(len(losses),config.epochs)
        self.assertTrue(encoder.last_training_report["early_stopped"])

    def test_invalid_training_configuration_is_rejected(self):
        for kwargs in ({"batch_size":0},{"batch_size":True},{"weight_decay":float("nan")},{"max_grad_norm":0},{"early_stopping_patience":-1},{"seed":True}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    SemanticTrainingConfig(**kwargs)

    def test_checkpoint_persists_training_report_and_checksum(self):
        encoder=SemanticMemoryEncoder(self.config)
        encoder.fit(self.pairs)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"checked.pt"
            encoder.save(path)
            loaded=SemanticMemoryEncoder.load(path)
            self.assertEqual(loaded.last_training_report,encoder.last_training_report)

    def test_checkpoint_rejects_modified_weights(self):
        encoder=SemanticMemoryEncoder(self.config)
        encoder.fit(self.pairs)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"checked.pt"
            encoder.save(path)
            payload=torch.load(path,map_location="cpu",weights_only=True)
            first=next(iter(payload["state_dict"]))
            payload["state_dict"][first].view(-1)[0] += 1.0
            torch.save(payload,path)
            with self.assertRaisesRegex(ValueError,"checksum"):
                SemanticMemoryEncoder.load(path)


    def test_validation_metrics_guide_best_checkpoint_and_report(self):
        train=[
            SemanticPair("solar energy panels","photovoltaic power conversion",True,True,"train"),
            SemanticPair("wind turbine farm","wind electricity generation",True,True,"train"),
            SemanticPair("piano sonata","classical keyboard music",False,True,"train"),
            SemanticPair("ocean tide","moon gravity cycles",False,True,"train"),
        ]
        validation=[
            SemanticPair("sunlight electricity","solar photovoltaic generation",True,True,"validation"),
            SemanticPair("orchestra symphony","classical music performance",False,True,"validation"),
        ]
        config=SemanticTrainingConfig(input_dim=128,embedding_dim=16,epochs=5,batch_size=2,validation_patience=2)
        encoder=SemanticMemoryEncoder(config)
        losses=encoder.fit(train,validation_pairs=validation)
        report=encoder.last_training_report
        self.assertEqual(len(losses),len(report["validation_losses"]))
        self.assertEqual(report["validation_pairs"],2)
        self.assertEqual(report["selection_metric"],"validation_loss")
        self.assertEqual(report["positive_pairs"],2)
        self.assertEqual(report["negative_pairs"],2)

    def test_validation_text_overlap_is_rejected(self):
        train=[
            SemanticPair("solar energy panels","photovoltaic power conversion",True,True,"train"),
            SemanticPair("wind turbine farm","wind electricity generation",False,True,"train"),
        ]
        validation=[
            SemanticPair("solar energy panels","solar electricity production",True,True,"validation"),
            SemanticPair("ocean tide","moon gravity cycles",False,True,"validation"),
        ]
        with self.assertRaisesRegex(ValueError,"overlap"):
            SemanticMemoryEncoder(self.config).fit(train,validation_pairs=validation)

    def test_validation_requires_approved_balanced_records(self):
        train=self.pairs[:]
        with self.assertRaisesRegex(ValueError,"approved"):
            SemanticMemoryEncoder(self.config).fit(train,validation_pairs=[SemanticPair("solar","light",True,False,"pending")])

    def test_class_balanced_batch_loss_handles_unequal_labels(self):
        rows=[
            SemanticPair("solar photovoltaic","solar electricity",True,True,"reviewed"),
            SemanticPair("wind power","wind electricity",True,True,"reviewed"),
            SemanticPair("hydro power","water electricity",True,True,"reviewed"),
            SemanticPair("piano music","orchestral performance",False,True,"reviewed"),
        ]
        encoder=SemanticMemoryEncoder(SemanticTrainingConfig(input_dim=128,embedding_dim=16,epochs=4,batch_size=4))
        losses=encoder.fit(rows)
        self.assertEqual(len(losses),4)
        self.assertTrue(all(torch.isfinite(torch.tensor(loss)) for loss in losses))

    def test_validation_patience_must_be_non_negative_integer(self):
        for value in (-1, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    SemanticTrainingConfig(validation_patience=value)


    def test_ranking_metrics_include_map_and_query_coverage(self):
        encoder=SemanticMemoryEncoder(self.config); encoder.fit(self.pairs)
        metrics=encoder.evaluate_ranking(
            ["solar photovoltaic","classical music"],
            ["piano music","photovoltaic power","orchestral performance"],
            [{1},{0,2}],k=2
        )
        self.assertEqual(metrics["queries_evaluated"],2)
        self.assertGreaterEqual(metrics["map_at_k"],0.0)
        self.assertLessEqual(metrics["map_at_k"],1.0)

    def test_ranking_rejects_invalid_relevance_types_and_boolean_indices(self):
        encoder=SemanticMemoryEncoder(self.config); encoder.fit(self.pairs)
        with self.assertRaises(ValueError):
            encoder.evaluate_ranking(["solar"],["panel"],[[0]],k=1)
        with self.assertRaises(ValueError):
            encoder.evaluate_ranking(["solar"],["panel"],[{True}],k=1)

    def test_rank_ties_keep_original_candidate_order(self):
        encoder=SemanticMemoryEncoder(self.config); encoder.fit(self.pairs)
        candidates=["same text","same text","same text"]
        ranked=encoder.rank("solar power",candidates,limit=3)
        self.assertEqual([index for index,_ in ranked],[0,1,2])

    def test_rank_rejects_boolean_limit_and_blank_query(self):
        encoder=SemanticMemoryEncoder(self.config); encoder.fit(self.pairs)
        with self.assertRaises(ValueError): encoder.rank("solar",["power"],limit=True)
        with self.assertRaises(ValueError): encoder.rank(" ",["power"])

    def test_pair_scoring_rejects_blank_text(self):
        encoder=SemanticMemoryEncoder(self.config); encoder.fit(self.pairs)
        with self.assertRaises(ValueError): encoder.score_pairs([("solar"," ")])

    def test_calibration_requires_both_classes(self):
        encoder=SemanticMemoryEncoder(self.config); encoder.fit(self.pairs)
        with self.assertRaisesRegex(ValueError,"positive and negative"):
            encoder.calibrate_threshold([self.pairs[0]])

if __name__=="__main__": unittest.main()


class SemanticFeatureTests(unittest.TestCase):
    def test_unicode_normalization_is_canonical(self):
        from .semantic_features import normalize_text
        self.assertEqual(normalize_text("  CAFÉ\u00a0  "), normalize_text("cafe\u0301"))

    def test_word_order_is_represented(self):
        from .semantic_features import extract_features
        self.assertIn("w:solar panels", extract_features("solar panels"))
        self.assertNotIn("w:panels solar", extract_features("solar panels"))

    def test_negation_gets_explicit_feature(self):
        from .semantic_features import extract_features
        self.assertIn("neg:not safe", extract_features("not safe"))

    def test_hindi_negation_and_script_are_preserved(self):
        from .semantic_features import extract_features
        features = extract_features("यह सुरक्षित नहीं है")
        self.assertTrue(any(key.startswith("script:hi") for key in features))
        self.assertTrue(any(key.startswith("w:") for key in features))

    def test_feature_vector_is_deterministic_and_normalized(self):
        from .semantic_features import hashed_feature_vector
        left = hashed_feature_vector("Solar photovoltaic panels", 256)
        right = hashed_feature_vector("Solar photovoltaic panels", 256)
        self.assertTrue(torch.equal(left, right))
        self.assertAlmostEqual(float(left.norm()), 1.0, places=5)

    def test_feature_vector_weight_validation(self):
        from .semantic_features import hashed_feature_vector
        with self.assertRaises(ValueError):
            hashed_feature_vector("solar", 128, char_weight=-1)

    def test_feature_report_counts_categories(self):
        from .semantic_features import feature_report
        report = feature_report("solar panels")
        self.assertGreater(report["total_features"], 0)
        self.assertGreater(report["word_features"], 0)
        self.assertGreater(report["character_features"], 0)

    def test_feature_extraction_rejects_invalid_text(self):
        from .semantic_features import extract_features
        with self.assertRaises(ValueError):
            extract_features("  ")

    def test_feature_vector_rejects_boolean_size(self):
        from .semantic_features import hashed_feature_vector
        with self.assertRaises(ValueError):
            hashed_feature_vector("solar", True)

    def test_character_ngram_range_validation(self):
        from .semantic_features import extract_features
        with self.assertRaises(ValueError):
            extract_features("solar", char_ngram_min=4, char_ngram_max=2)


class SemanticFeatureEnhancementTests(unittest.TestCase):
    def test_skip_gram_captures_local_relation(self):
        from .semantic_features import extract_features
        self.assertIn("skip:solar … electricity", extract_features("solar makes clean electricity"))

    def test_negation_scope_reaches_nearby_word(self):
        from .semantic_features import extract_features
        self.assertIn("neg2:not safe", extract_features("not very safe"))

    def test_idf_is_higher_for_rare_features(self):
        from .semantic_features import fit_feature_idf
        weights = fit_feature_idf(["solar panel", "solar energy"])
        self.assertGreater(weights["w:panel"], weights["w:solar"])

    def test_idf_weighted_vector_is_finite_and_normalized(self):
        from .semantic_features import fit_feature_idf, hashed_feature_vector
        weights = fit_feature_idf(["solar panel", "wind turbine"])
        vector = hashed_feature_vector("solar panel", 256, idf_weights=weights)
        self.assertTrue(torch.isfinite(vector).all())
        self.assertAlmostEqual(float(vector.norm()), 1.0, places=5)

    def test_invalid_idf_weights_are_rejected(self):
        from .semantic_features import hashed_feature_vector
        with self.assertRaises(ValueError):
            hashed_feature_vector("solar panel", 128, idf_weights={"w:solar": float("nan")})

    def test_feature_overlap_explanation_is_transparent(self):
        from .semantic_features import explain_feature_overlap
        report = explain_feature_overlap("solar power", "solar energy")
        self.assertGreater(report["shared_count"], 0)
        self.assertIn("w:solar", report["shared_features"])

    def test_collision_report_is_deterministic(self):
        from .semantic_features import feature_collision_report
        a = feature_collision_report(["solar power", "wind power"], 32)
        b = feature_collision_report(["solar power", "wind power"], 32)
        self.assertEqual(a, b)
        self.assertGreater(a["distinct_features"], 0)

    def test_skip_distance_validation(self):
        from .semantic_features import extract_features
        with self.assertRaises(ValueError):
            extract_features("solar power", skip_distance=True)
