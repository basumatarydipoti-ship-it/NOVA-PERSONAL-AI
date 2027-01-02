import json
from pathlib import Path
from .learning_loop import ContinuousLearningLoop
from .practice_runner import run_practice_attempts

class FakeEngine:
    calls = 0
    def __init__(self, checkpoint, device="cpu"):
        self.checkpoint = checkpoint
    def generate(self, prompt, **kwargs):
        type(self).calls += 1
        return {"text": "A photovoltaic cell converts sunlight into electricity.", "generated_tokens": 9}

def test_runner_generates_pending_attempt_and_does_not_grade_or_train(tmp_path):
    db = tmp_path / "study.sqlite3"
    loop = ContinuousLearningLoop(db)
    source = tmp_path / "approved.jsonl"
    row = {
        "material_id": "solar-1", "title": "Solar conversion",
        "text": "A photovoltaic solar cell converts sunlight directly into electrical energy through the photovoltaic effect. System output depends on irradiance, temperature, shading and equipment losses.",
        "source_url": "https://example.org/solar", "license": "CC-BY-4.0",
        "language": "en", "approved_for_study": True,
    }
    source.write_text(json.dumps(row), encoding="utf-8")
    loop.ingest_approved_jsonl(source)
    assert loop.build_practice()["new_tasks"] == 1
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"test-checkpoint")
    output = tmp_path / "attempts.json"
    result = run_practice_attempts(
        database=db, checkpoint=checkpoint, output_path=output,
        engine_factory=FakeEngine,
    )
    assert result["attempted"] == 1
    assert result["records"][0]["review_status"] == "pending_semantic_review"
    assert result["records"][0]["approved_for_training"] is False
    assert result["semantic_grading_performed"] is False
    assert result["neural_training_started"] is False
    assert loop.stats()["attempts"] == 0
    assert json.loads(output.read_text())["attempted"] == 1

def test_runner_deduplicates_same_task_and_checkpoint(tmp_path):
    db = tmp_path / "study.sqlite3"
    loop = ContinuousLearningLoop(db)
    source = tmp_path / "approved.jsonl"
    row = {
        "material_id": "solar-2", "title": "Solar basics",
        "text": "Photovoltaic modules convert sunlight into electrical energy. Temperature and shading affect output and system performance.",
        "source_url": "https://example.org/solar2", "license": "CC-BY-4.0",
        "language": "en", "approved_for_study": True,
    }
    source.write_text(json.dumps(row), encoding="utf-8")
    loop.ingest_approved_jsonl(source)
    loop.build_practice()
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"same-checkpoint")
    first = run_practice_attempts(database=db, checkpoint=checkpoint,
                                  output_path=tmp_path / "first.json", engine_factory=FakeEngine)
    second = run_practice_attempts(database=db, checkpoint=checkpoint,
                                   output_path=tmp_path / "second.json", engine_factory=FakeEngine)
    assert first["attempted"] == 1
    assert second["attempted"] == 0
    assert second["skipped_existing"] == 1

def test_runner_rejects_invalid_limit(tmp_path):
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"x")
    try:
        run_practice_attempts(database=tmp_path / "study.sqlite3",
                              checkpoint=checkpoint, output_path=tmp_path / "out.json",
                              limit=0, engine_factory=FakeEngine)
    except ValueError as exc:
        assert "limit" in str(exc)
    else:
        raise AssertionError("invalid limit was accepted")
