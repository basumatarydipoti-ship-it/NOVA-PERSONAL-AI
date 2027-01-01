import tempfile, unittest
from pathlib import Path
from .memory import MemoryStore
from .semantic_memory import SemanticMemoryEncoder, SemanticPair, SemanticTrainingConfig
from .semantic_index import SemanticMemoryIndex

class SemanticIndexTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.store=MemoryStore(Path(self.temp.name)/"mem.db")
        self.target=self.store.add("Photovoltaic panels convert sunlight into electricity.",importance=5)
        self.store.add("Classical piano and orchestral music.",importance=2)
        pairs=[
            SemanticPair("solar photovoltaic panels","sunlight converted into electricity",True,True,"reviewed"),
            SemanticPair("renewable energy farm","photovoltaic power generation",True,True,"reviewed"),
            SemanticPair("classical piano composition","orchestral music performance",True,True,"reviewed"),
            SemanticPair("solar photovoltaic panels","classical piano composition",False,True,"reviewed"),
        ]
        self.encoder=SemanticMemoryEncoder(SemanticTrainingConfig(input_dim=256,embedding_dim=32,epochs=6,learning_rate=.02)); self.encoder.fit(pairs)
    def tearDown(self): self.temp.cleanup()
    def test_build_and_search_index(self):
        index=SemanticMemoryIndex.build(self.store,self.encoder)
        result=index.search("solar photovoltaic",self.store,self.encoder,limit=2)
        self.assertEqual(result[0].memory.memory_id,self.target.memory_id)
        self.assertIn("semantic:index",result[0].matched_terms)
    def test_stale_index_detects_memory_add_and_edit(self):
        index=SemanticMemoryIndex.build(self.store,self.encoder)
        self.store.add("New active memory")
        with self.assertRaisesRegex(RuntimeError,"stale"): index.search("solar",self.store,self.encoder)
        rebuilt=SemanticMemoryIndex.build(self.store,self.encoder)
        self.store.correct(self.target.memory_id,"Updated photovoltaic memory")
        with self.assertRaisesRegex(RuntimeError,"stale"): rebuilt.search("solar",self.store,self.encoder)
    def test_index_rejects_different_encoder(self):
        index=SemanticMemoryIndex.build(self.store,self.encoder)
        other=SemanticMemoryEncoder(SemanticTrainingConfig(input_dim=256,embedding_dim=32,epochs=6,learning_rate=.02)); other.fit([
            SemanticPair("one","two",True,True,"reviewed"),SemanticPair("three","four",False,True,"reviewed")])
        with self.assertRaisesRegex(ValueError,"different encoder"): index.search("solar",self.store,other)
    def test_checkpoint_round_trip(self):
        index=SemanticMemoryIndex.build(self.store,self.encoder)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"index.pt"; index.save(path); loaded=SemanticMemoryIndex.load(path)
            self.assertEqual(loaded.entries,index.entries)
            self.assertTrue((loaded.vectors==index.vectors).all())
    def test_requires_trained_encoder(self):
        with self.assertRaisesRegex(ValueError,"trained"): SemanticMemoryIndex.build(self.store,SemanticMemoryEncoder(self.encoder.config))

if __name__=="__main__": unittest.main()
