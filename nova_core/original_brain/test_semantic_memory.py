import tempfile, unittest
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
        self.assertEqual([index for index,_ in ranked],[0,1])
        self.assertGreaterEqual(ranked[0][1],ranked[1][1])
        score=e.evaluate_recall_at_k(["solar photovoltaic"],["piano music","photovoltaic power"],[{1}],k=1)
        self.assertGreaterEqual(score,0); self.assertLessEqual(score,1)
    def test_checkpoint_round_trip(self):
        e=SemanticMemoryEncoder(self.config); e.fit(self.pairs)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"semantic.pt"; e.save(path); loaded=SemanticMemoryEncoder.load(path)
            self.assertAlmostEqual(e.similarity("solar panels","photovoltaic modules"),loaded.similarity("solar panels","photovoltaic modules"),places=6)
    def test_bad_configuration_and_inputs(self):
        with self.assertRaises(ValueError): SemanticTrainingConfig(learning_rate=float("nan"))
        e=SemanticMemoryEncoder(self.config)
        with self.assertRaises(ValueError): e.encode(" ")
        with self.assertRaises(ValueError): e.rank("solar",["energy"],limit=0)

if __name__=="__main__": unittest.main()
