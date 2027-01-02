import json
import tempfile
import unittest
from pathlib import Path

from nova_core.original_brain.learning_daemon import run


class LearningDaemonTests(unittest.TestCase):
    def test_one_shot_cycle_writes_restart_safe_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            approved = root / "approved"
            approved.mkdir()
            row = {
                "material_id": "m1",
                "title": "Solar fundamentals",
                "text": "A photovoltaic solar cell converts sunlight directly into electrical energy through the photovoltaic effect. System output depends on irradiance, temperature, shading and equipment losses.",
                "source_url": "https://example.org/solar",
                "license": "CC-BY-4.0",
                "language": "en",
                "approved_for_study": True,
            }
            (approved / "solar.jsonl").write_text(json.dumps(row), encoding="utf-8")
            state = root / "state.json"
            result = run(root / "study.sqlite3", approved, state, 30, True)
            payload = json.loads(state.read_text(encoding="utf-8"))
            self.assertEqual(result, 0)
            self.assertEqual(payload["status"], "stopped")
            self.assertEqual(payload["cycles_completed"], 1)
            self.assertFalse(payload["neural_training_started"])
            self.assertFalse(payload["model_promoted"])
            self.assertFalse(payload["production_changed"])
            self.assertEqual(payload["progress"]["tasks"][0]["attempts"], 0)


if __name__ == "__main__":
    unittest.main()
