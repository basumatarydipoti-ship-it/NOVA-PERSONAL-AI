import tempfile, unittest
from pathlib import Path
from .semantic_dataset import SemanticDataset, build_semantic_dataset
from .semantic_memory import SemanticPair, SemanticTrainingConfig
from .semantic_training import train_semantic_candidate

def rows():
    result=[]
    for g in range(4):
        a,b,c,d=(f"topic {g} {x}" for x in ("alpha","beta","gamma","delta"))
        result += [SemanticPair(a,b,True,True,"pos"),SemanticPair(c,d,True,True,"pos"),SemanticPair(a,c,False,True,"neg"),SemanticPair(b,d,False,True,"neg")]
    return result

class SemanticTrainingTests(unittest.TestCase):
    def setUp(self):
        self.dataset=build_semantic_dataset(rows(),seed=4); self.config=SemanticTrainingConfig(input_dim=128,embedding_dim=16,epochs=3,learning_rate=.02)
    def test_approval_required(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"candidate.pt"
            with self.assertRaises(PermissionError): train_semantic_candidate(self.dataset,p,config=self.config)
            self.assertFalse(p.exists())
    def test_trains_train_split_and_evaluates_holdout(self):
        with tempfile.TemporaryDirectory() as d:
            report=train_semantic_candidate(self.dataset,Path(d)/"candidate.pt",approved=True,config=self.config)
            self.assertEqual(report.train_pairs,len(self.dataset.train)); self.assertEqual(report.evaluation_pairs,len(self.dataset.evaluation))
            self.assertEqual(report.dataset_sha256,self.dataset.dataset_sha256); self.assertEqual(len(report.checkpoint_sha256),64)
            self.assertIn("accuracy",report.evaluation_metrics); self.assertEqual(len(report.training_losses),3)
    def test_rejects_invalid_threshold_before_creating_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"candidate.pt"
            with self.assertRaises(ValueError): train_semantic_candidate(self.dataset,path,approved=True,config=self.config,threshold=float("nan"))
            self.assertFalse(path.exists())
    def test_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"candidate.pt"; p.write_bytes(b"keep")
            with self.assertRaises(FileExistsError): train_semantic_candidate(self.dataset,p,approved=True,config=self.config)
            self.assertEqual(p.read_bytes(),b"keep")


    def test_training_rejects_manually_constructed_invalid_dataset(self):
        bad=SemanticDataset(self.dataset.train,self.dataset.evaluation,"f"*64)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"candidate.pt"
            with self.assertRaisesRegex(ValueError,"checksum"):
                train_semantic_candidate(bad,path,approved=True,config=self.config)
            self.assertFalse(path.exists())

if __name__=="__main__": unittest.main()
