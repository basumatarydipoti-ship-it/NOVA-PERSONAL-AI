import json
import tempfile
import unittest
from pathlib import Path

from nova_core.original_brain.teacher_student_cycle import run_cycle


class FakeTeacher:
    def __init__(self):
        self.calls = 0

    def ask(self, prompt):
        self.calls += 1
        if "Create one challenging" in prompt:
            return json.dumps({"question": "Explain the photovoltaic effect.", "reference_answer": "Light creates electrical charge carriers."})
        return json.dumps({"score": 35, "feedback": "Partially correct.", "key_missing": ["charge carriers"]})


class TeacherStudentCycleTests(unittest.TestCase):
    def test_teacher_student_cycle_keeps_data_pending(self):
        # The test uses a tiny valid checkpoint built from the project's own model.
        import torch
        from nova_core.original_brain.model_v2 import NovaV2Config, NovaLanguageModelV2
        from nova_core.original_brain.tokenizer import ByteTokenizer, tokenizer_to_dict

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenizer = ByteTokenizer()
            config = NovaV2Config(vocab_size=tokenizer.vocab_size, max_sequence_length=128,
                                 width=32, layers=1, heads=2)
            model = NovaLanguageModelV2(config)
            checkpoint = root / "student.pt"
            payload = model.checkpoint_payload()
            payload["tokenizer"] = tokenizer_to_dict(tokenizer)
            torch.save(payload, checkpoint)
            materials = root / "materials.jsonl"
            materials.write_text(json.dumps({
                "material_id": "solar-1", "title": "Solar basics",
                "text": "A photovoltaic cell converts sunlight into electrical energy through the photovoltaic effect.",
                "source_url": "https://example.org/solar", "license": "CC-BY-4.0",
                "language": "en", "approved_for_study": True,
            }), encoding="utf-8")
            output = root / "pending.json"
            teacher = FakeTeacher()
            summary = run_cycle(checkpoint=checkpoint, materials_path=materials,
                                output_path=output, teacher=teacher, max_materials=1)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertGreaterEqual(teacher.calls, 2)
            self.assertLessEqual(teacher.calls, 3)
            self.assertEqual(summary["materials_processed"], 1)
            self.assertFalse(summary["training_started"])
            self.assertIn("initial_score", result["records"][0])
            self.assertIn("final_score", result["records"][0])
            self.assertIn("attempts", result["records"][0])
            self.assertLessEqual(summary["revision_attempts"], 1)
            self.assertFalse(summary["model_promoted"])
            self.assertFalse(result["records"][0]["approved_for_training"])
            self.assertEqual(result["records"][0]["review_status"], "pending_owner_review")


if __name__ == "__main__":
    unittest.main()
