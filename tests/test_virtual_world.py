from nova_core.original_brain.virtual_world import (
    build_world, export_reference_lessons, grade_answer, make_task, world_report,
)


def test_world_is_deterministic_and_balanced():
    first = build_world(seed=17, tasks_per_cell=3)
    second = build_world(seed=17, tasks_per_cell=3)
    assert first == second
    assert len(first) == 18
    report = world_report(first)
    assert report["domain_counts"] == {
        "math": 6, "solar_engineering": 6, "reasoning": 6
    }
    assert report["language_counts"] == {"en": 9, "hi": 9}


def test_numeric_and_solar_answers_are_independently_gradeable():
    math = make_task("math", seed=1, index=0)
    assert grade_answer(math, math.expected_answer)["passed"]
    solar = make_task("solar_engineering", seed=1, index=0)
    assert grade_answer(solar, solar.expected_answer)["passed"]
    assert not grade_answer(solar, "999999")["passed"]


def test_export_never_self_approves_training(tmp_path):
    tasks = build_world(tasks_per_cell=1)
    result = export_reference_lessons(tasks, tmp_path / "lessons.jsonl")
    assert result["records"] == 6
    assert result["approved_for_training"] is False
    rows = (tmp_path / "lessons.jsonl").read_text(encoding="utf-8").splitlines()
    assert all('"approved_for_training": false' in row for row in rows)


def test_invalid_inputs_are_rejected():
    import pytest
    with pytest.raises(ValueError):
        make_task("unknown", seed=1, index=0)
    with pytest.raises(ValueError):
        build_world(tasks_per_cell=0)
