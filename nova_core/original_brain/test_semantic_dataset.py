import tempfile, unittest
from pathlib import Path
from .semantic_memory import SemanticPair
from .semantic_dataset import build_semantic_dataset, load_semantic_pairs, write_semantic_pairs

def sample_pairs():
    rows=[]
    for group in range(4):
        a,b,c,d=(f"topic {group} {x}" for x in ("alpha","beta","gamma","delta"))
        rows += [SemanticPair(a,b,True,True,"positive"),SemanticPair(c,d,True,True,"positive"),SemanticPair(a,c,False,True,"negative"),SemanticPair(b,d,False,True,"negative")]
    return rows

class SemanticDatasetTests(unittest.TestCase):
    def test_deterministic_and_balanced_split(self):
        a=build_semantic_dataset(sample_pairs(),seed=5); self.assertEqual(a,build_semantic_dataset(sample_pairs(),seed=5))
        self.assertGreater(a.train_positive,0); self.assertGreater(a.train_negative,0); self.assertGreater(a.evaluation_positive,0); self.assertGreater(a.evaluation_negative,0)
    def test_no_text_leakage(self):
        d=build_semantic_dataset(sample_pairs(),seed=5)
        train={x.casefold() for p in d.train for x in (p.left,p.right)}; ev={x.casefold() for p in d.evaluation for x in (p.left,p.right)}
        self.assertFalse(train&ev)
    def test_dedup_and_conflicting_labels(self):
        rows=sample_pairs(); self.assertEqual(sum(map(len,(build_semantic_dataset(rows+[rows[0]]).train,build_semantic_dataset(rows+[rows[0]]).evaluation))),len(rows))
        p=rows[0]; rows.append(SemanticPair(p.right,p.left,False,True,"conflict"))
        with self.assertRaisesRegex(ValueError,"conflicting labels"): build_semantic_dataset(rows)
    def test_unapproved_and_connected_only_data_rejected(self):
        rows=sample_pairs(); p=rows[0]; rows[0]=SemanticPair(p.left,p.right,p.related,False,p.source)
        with self.assertRaisesRegex(ValueError,"unapproved"): build_semantic_dataset(rows)
        connected=[SemanticPair("a","b",True,True,"x"),SemanticPair("b","c",False,True,"x"),SemanticPair("c","d",True,True,"x"),SemanticPair("d","e",False,True,"x")]
        with self.assertRaisesRegex(ValueError,"disjoint"): build_semantic_dataset(connected)
    def test_jsonl_round_trip_and_bad_line(self):
        rows=sample_pairs()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"pairs.jsonl"; write_semantic_pairs(p,rows); self.assertEqual(load_semantic_pairs(p),rows)
            p.write_text('{"left":"a"}\n',encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"line 1"): load_semantic_pairs(p)
    def test_summary_hash_and_validation(self):
        data=build_semantic_dataset(sample_pairs()); self.assertEqual(len(data.dataset_sha256),64); self.assertEqual(data.summary()["train_pairs"],len(data.train))
        with self.assertRaises(ValueError): build_semantic_dataset(sample_pairs(),evaluation_fraction=0)
        with self.assertRaises(ValueError): build_semantic_dataset(sample_pairs(),seed=True)

if __name__=="__main__": unittest.main()
