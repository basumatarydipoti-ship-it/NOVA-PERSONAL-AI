import tempfile, unittest
from pathlib import Path
from .semantic_memory import SemanticPair
from .semantic_dataset import SemanticDataset, build_semantic_dataset, validate_semantic_dataset, load_semantic_pairs, write_semantic_pairs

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


    def test_validator_detects_tampered_dataset_digest(self):
        data=build_semantic_dataset(sample_pairs())
        tampered=SemanticDataset(data.train,data.evaluation,"0"*64)
        with self.assertRaisesRegex(ValueError,"checksum"):
            validate_semantic_dataset(tampered)

    def test_validator_detects_manual_split_leakage(self):
        data=build_semantic_dataset(sample_pairs())
        overlap=data.train[0].left
        evaluation=list(data.evaluation)
        original=evaluation[0]
        evaluation[0]=SemanticPair(overlap,original.right,original.related,True,original.source)
        tampered=SemanticDataset(data.train,tuple(evaluation),data.dataset_sha256)
        with self.assertRaisesRegex(ValueError,"overlap"):
            validate_semantic_dataset(tampered)

    def test_reversed_pair_orientation_has_same_dataset_hash(self):
        rows=sample_pairs()
        first=build_semantic_dataset(rows)
        reversed_rows=[SemanticPair(p.right,p.left,p.related,p.approved,p.source) for p in rows]
        second=build_semantic_dataset(reversed_rows)
        self.assertEqual(first.dataset_sha256,second.dataset_sha256)

if __name__=="__main__": unittest.main()
