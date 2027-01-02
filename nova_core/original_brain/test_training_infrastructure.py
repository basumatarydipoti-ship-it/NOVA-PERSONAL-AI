"""V2.1 training infrastructure and preference optimisation tests."""
import json,tempfile,unittest
from pathlib import Path
import torch
from .training_infrastructure import TrainingPlan,build_training_plan,TrainingRunLedger,inspect_v2_checkpoint,save_training_snapshot,restore_training_snapshot,sha256_file
from .model_v2 import NovaV2Config,NovaLanguageModelV2
from .tokenizer import ByteTokenizer,tokenizer_to_dict
from .preference_training_v2 import PreferenceTurnDataset,DPOConfig,train_v2_preference_candidate


class TrainingInfrastructureTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
    def tearDown(self):
        self.tmp.cleanup()
    def write(self,path,rows):
        path=Path(path)
        path.write_text("".join(json.dumps(row)+"\n" for row in rows),encoding="utf-8")
        return path
    def test_plan_reports_hardware_and_effective_batch(self):
        report=build_training_plan(TrainingPlan(vocab_size=260,context_length=32,width=16,layers=1,heads=2,batch_size=2,gradient_accumulation_steps=3,device="cpu"))
        self.assertEqual(report["selected_device"],"cpu")
        self.assertEqual(report["effective_batch_size"],6)
        self.assertGreater(report["estimated_parameters"],0)
        self.assertFalse(report["training_started"])
    def test_plan_rejects_invalid_precision_and_dimensions(self):
        with self.assertRaises(ValueError):TrainingPlan(width=15,heads=2)
        with self.assertRaises(ValueError):build_training_plan(TrainingPlan(device="cpu",precision="bf16"))
    def test_run_ledger_lifecycle_and_hashes(self):
        data=self.root/"data.jsonl";data.write_text('{"text":"approved"}\n')
        checkpoint=self.root/"model.pt";checkpoint.write_bytes(b"checkpoint")
        ledger=TrainingRunLedger(self.root/"runs.sqlite")
        run=ledger.start(stage="pretraining",dataset_path=data,config={"seed":7})
        self.assertEqual(ledger.get(run["run_id"])["status"],"running")
        finished=ledger.finish(run["run_id"],checkpoint_path=checkpoint,metrics={"loss":1.2})
        self.assertEqual(finished["status"],"completed")
        self.assertEqual(finished["metrics"],{"loss":1.2})
        with self.assertRaises(ValueError):ledger.fail(run["run_id"],"late failure")
    def test_run_ledger_failure_is_terminal(self):
        data=self.root/"data.jsonl";data.write_text("x")
        ledger=TrainingRunLedger(self.root/"runs.sqlite")
        run=ledger.start(stage="sft",dataset_path=data,config={})
        self.assertEqual(ledger.fail(run["run_id"],"synthetic failure")["status"],"failed")
        with self.assertRaises(ValueError):ledger.finish(run["run_id"],checkpoint_path=data,metrics={})
    def test_training_snapshot_round_trip_and_dataset_guard(self):
        config=NovaV2Config(vocab_size=260,max_sequence_length=32,width=16,layers=1,heads=2)
        model=NovaLanguageModelV2(config)
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
        data=self.root/"data.jsonl";data.write_text("approved training bytes")
        digest=sha256_file(data)
        snapshot=self.root/"resume.pt"
        saved=save_training_snapshot(snapshot,model=model,optimizer=optimizer,stage="pretraining",dataset_sha256=digest,step=7,config={"seed":9})
        self.assertTrue(saved["snapshot_saved"])
        restored=restore_training_snapshot(snapshot,model=model,optimizer=optimizer,expected_stage="pretraining",expected_dataset_sha256=digest)
        self.assertEqual(restored["step"],7)
        with self.assertRaises(ValueError):
            restore_training_snapshot(snapshot,model=model,optimizer=optimizer,expected_stage="conversation",expected_dataset_sha256=digest)
        with self.assertRaises(ValueError):
            restore_training_snapshot(snapshot,model=model,optimizer=optimizer,expected_stage="pretraining",expected_dataset_sha256="0"*64)

    def test_checkpoint_inspection_checks_architecture_and_weights(self):
        config=NovaV2Config(vocab_size=260,max_sequence_length=32,width=16,layers=1,heads=2)
        model=NovaLanguageModelV2(config)
        path=self.root/"base.pt"
        payload=model.checkpoint_payload();payload["tokenizer"]=tokenizer_to_dict(ByteTokenizer())
        torch.save(payload,path)
        report=inspect_v2_checkpoint(path)
        self.assertTrue(report["integrity_passed"])
        self.assertEqual(report["architecture"],"nova_v2_rope_rmsnorm_swiglu")
    def test_dpo_dataset_masks_prompt_tokens(self):
        base={"approved_for_training":True,"language":"en","source_url":"https://example.org/source","license":"CC-BY-4.0","license_url":"https://example.org/license"}
        path=self.write(self.root/"prefs.jsonl",[
            {**base,"prompt":"question","chosen":"good answer","rejected":"bad answer","split":"train"},
            {**base,"prompt":"eval question","chosen":"good eval","rejected":"bad eval","split":"eval"},
        ])
        ds=PreferenceTurnDataset(path,ByteTokenizer(),split="train",sequence_length=32)
        chosen,_=ds[0]
        inputs,targets,mask=chosen
        self.assertEqual(len(inputs),len(targets))
        self.assertTrue(any(mask))
        self.assertFalse(all(mask))
    def test_dpo_trains_separate_candidate_and_preserves_baseline(self):
        base={"approved_for_training":True,"language":"en","source_url":"https://example.org/source","license":"CC-BY-4.0","license_url":"https://example.org/license"}
        data=self.write(self.root/"prefs.jsonl",[
            {**base,"prompt":"train question","chosen":"good response","rejected":"bad response","split":"train"},
            {**base,"prompt":"heldout question","chosen":"good heldout","rejected":"bad heldout","split":"eval"},
        ])
        config=NovaV2Config(vocab_size=260,max_sequence_length=32,width=16,layers=1,heads=2)
        model=NovaLanguageModelV2(config)
        baseline=self.root/"baseline.pt";payload=model.checkpoint_payload();payload["tokenizer"]=tokenizer_to_dict(ByteTokenizer());torch.save(payload,baseline)
        before=baseline.read_bytes()
        candidate=self.root/"candidate.pt"
        report=train_v2_preference_candidate(data,baseline,candidate,config=DPOConfig(epochs=1,batch_size=1,learning_rate=1e-5))
        self.assertTrue(candidate.is_file())
        self.assertEqual(baseline.read_bytes(),before)
        self.assertEqual(report["stage"],"preference_dpo")
        self.assertFalse(report["promotion_performed"])
        self.assertGreaterEqual(report["heldout_preference"]["pairs"],1)


if __name__=="__main__":unittest.main()
