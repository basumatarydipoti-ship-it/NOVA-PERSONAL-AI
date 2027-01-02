import json

from nova_core.original_brain.learning_loop import ContinuousLearningLoop


def test_only_explicitly_approved_material_is_imported(tmp_path):
    source = tmp_path / "materials.jsonl"
    rows = [
        {
            "material_id": "m1", "title": "Solar basics",
            "text": "A photovoltaic solar cell converts sunlight directly into electrical energy through the photovoltaic effect. System output depends on irradiance, temperature, shading and equipment losses.",
            "source_url": "https://example.org/solar", "license": "CC-BY-4.0",
            "language": "en", "approved_for_study": True,
        },
        {
            "material_id": "m2", "title": "Unreviewed",
            "text": "This unreviewed content must never enter the study queue.",
            "source_url": "https://example.org/unreviewed", "license": "CC-BY-4.0",
            "language": "en", "approved_for_study": False,
        },
    ]
    source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    loop = ContinuousLearningLoop(tmp_path / "loop.sqlite3")
    result = loop.ingest_approved_jsonl(source)
    assert result == {"imported": 1, "rejected_or_unapproved": 1}
    assert loop.stats()["materials"] == 1


def test_practice_loop_records_progress_and_prioritises_weak_task(tmp_path):
    loop = ContinuousLearningLoop(tmp_path / "loop.sqlite3")
    material = tmp_path / "materials.jsonl"
    row = {
        "material_id": "solar-1", "title": "Photovoltaic conversion",
        "text": "A photovoltaic solar cell converts sunlight directly into electrical energy through the photovoltaic effect. System output depends on irradiance, temperature, shading and equipment losses.",
        "source_url": "https://example.org/solar", "license": "CC-BY-4.0",
        "language": "en", "approved_for_study": True,
    }
    material.write_text(json.dumps(row), encoding="utf-8")
    loop.ingest_approved_jsonl(material)
    assert loop.build_practice()["new_tasks"] == 1
    task = loop.next_tasks()[0]
    result = loop.submit_answer(task["task_id"], "A photovoltaic cell converts sunlight into electrical energy through the photovoltaic effect.")
    assert result["score"] > 0
    assert loop.stats()["attempts"] == 1
    assert loop.report()["tasks"][0]["attempts"] == 1


def test_empty_loop_is_safe(tmp_path):
    loop = ContinuousLearningLoop(tmp_path / "loop.sqlite3")
    assert loop.build_practice()["new_tasks"] == 0
    assert loop.next_tasks() == []
