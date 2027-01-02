"""Run a bounded bilingual original-brain research candidate campaign."""
from __future__ import annotations
import hashlib
import json
import re
from collections import Counter
from urllib.parse import urlsplit, urlunsplit
from pathlib import Path
from .candidate_pipeline import evaluate_v2_checkpoint
from .corpus import validate_corpus
from .generation_v2 import V2CheckpointGenerator
from .model_v2 import NovaV2Config
from .pretraining_v2 import PretrainingConfig, train_v2_pretraining
from .supervised_v2 import SupervisedTrainingConfig, train_v2_supervised
from .tokenizer import BPETokenizer

def _source_group_key(source_url: str) -> str:
    """Group page anchors together, but preserve explicit per-record identifiers."""
    parsed = urlsplit(source_url.strip())
    fragment = parsed.fragment
    # The checked-in seed corpus uses #record-NNN identifiers for distinct
    # synthetic records stored in one JSONL file; those are not page anchors.
    if re.fullmatch(r"record-[A-Za-z0-9_-]+", fragment):
        return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path,
                           parsed.query, fragment))
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path,
                       parsed.query, ""))


def prepare_training_records(records: list[dict], *, validation_fraction: float = 0.1) -> list[dict]:
    """Create a deterministic source-grouped validation split without moving eval data."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    threshold = int(validation_fraction * (2 ** 64))
    prepared = []
    group_languages: dict[str, set[str]] = {}
    group_is_validation: dict[str, bool] = {}
    for row in records:
        item = dict(row)
        if item.get("approved_for_training") is True and item.get("split", "train") == "train":
            source_url = item.get("source_url")
            if not isinstance(source_url, str) or not source_url.strip():
                raise ValueError("approved training records require a source_url")
            group = _source_group_key(source_url)
            digest = hashlib.sha256(group.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:8], "big")
            group_is_validation.setdefault(group, bucket < threshold)
            language = item.get("language")
            if language in {"en", "hi"}:
                group_languages.setdefault(group, set()).add(language)
            item["_campaign_source_group"] = group
        prepared.append(item)

    # Guarantee bilingual validation coverage by moving whole source groups only.
    for language in ("en", "hi"):
        has_validation = any(
            row.get("approved_for_training") is True and row.get("language") == language
            and row.get("split") == "train"
            and group_is_validation.get(row.get("_campaign_source_group"), False)
            for row in prepared
        )
        if not has_validation:
            candidates = sorted(group for group, langs in group_languages.items() if language in langs)
            if not candidates:
                raise ValueError(f"no approved {language} training records available for validation")
            group_is_validation[candidates[0]] = True

    for item in prepared:
        group = item.pop("_campaign_source_group", None)
        if group is not None:
            item["split"] = "validation" if group_is_validation[group] else "train"
    return prepared

def main() -> None:
    source = Path("nova_core/original_brain/seed_conversations.jsonl")
    report = validate_corpus(source)
    if report.get("errors"):
        raise SystemExit("Seed corpus invalid: " + "; ".join(report["errors"][:10]))
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    prepared = prepare_training_records(records)
    out = Path("candidate")
    out.mkdir(exist_ok=True)
    dataset = out / "training-corpus.jsonl"
    dataset.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in prepared), encoding="utf-8")
    prepared_report = validate_corpus(dataset)
    if prepared_report.get("errors"):
        raise SystemExit("Prepared corpus invalid: " + "; ".join(prepared_report["errors"][:10]))
    train_texts, split_counts, languages = [], Counter(), Counter()
    for row in prepared:
        if row.get("approved_for_training") is True:
            split_counts[row.get("split", "train")] += 1
            if row.get("split", "train") == "train":
                for msg in row.get("messages", []):
                    if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                        train_texts.append(msg["content"])
                languages[row.get("language", "unknown")] += 1
    tokenizer = BPETokenizer.train(train_texts, vocab_size=768, min_frequency=2)
    config = NovaV2Config(vocab_size=tokenizer.vocab_size, max_sequence_length=256, width=160, layers=4, heads=4, dropout=0.08)
    pre = train_v2_pretraining(dataset, str(out / "nova-massive-pretrained.pt"),
        model_config=config, tokenizer=tokenizer,
        training_config=PretrainingConfig(epochs=20, batch_size=8, learning_rate=0.00025, weight_decay=0.1, seed=20270102, device="cpu"))
    sft = train_v2_supervised(dataset, str(out / "nova-massive-conversation.pt"),
        model_config=config, tokenizer=tokenizer, stage="conversation",
        initial_checkpoint_path=str(out / "nova-massive-pretrained.pt"),
        training_config=SupervisedTrainingConfig(epochs=80, batch_size=8, learning_rate=0.000035,
            weight_decay=0.04, early_stopping_patience=12, min_delta=0.0003, seed=20270103, device="cpu"))
    pretraining_baseline = evaluate_v2_checkpoint(
        dataset=dataset, checkpoint=str(out / "nova-massive-pretrained.pt"),
        stage="conversation", batch_size=8, device="cpu",
    )
    heldout = evaluate_v2_checkpoint(
        dataset=dataset, checkpoint=str(out / "nova-massive-conversation.pt"),
        stage="conversation", batch_size=8, device="cpu",
    )
    supervised_loss_delta = heldout["loss"] - pretraining_baseline["loss"]
    supervised_loss_change_pct = (
        100.0 * supervised_loss_delta / pretraining_baseline["loss"]
        if pretraining_baseline["loss"] else None
    )
    gen = V2CheckpointGenerator(str(out / "nova-massive-conversation.pt"))
    prompts = [
        "<user>\nMaster: Introduce yourself and explain your role.\n<assistant>\n",
        "<user>\nMaster: Explain a solar PV system from sunlight to grid export.\n<assistant>\n",
        "<user>\nMaster: Before leasing land for a solar project, what documents and risks should be checked?\n<assistant>\n",
        "<user>\nMaster: A 5 MW plant exports 18,000 kWh in a day. Calculate its capacity factor.\n<assistant>\n",
        "<user>\nMaster: Explain the difference between correlation and causation.\n<assistant>\n",
        "<user>\nMaster: Solve 17% of 2,40,000 and show the calculation.\n<assistant>\n",
        "<user>\nMaster: Explain why a model can have lower loss but still produce poor answers.\n<assistant>\n",
        "<user>\nMaster: मुझे आसान हिंदी में सौर ऊर्जा और इन्वर्टर का काम समझाओ।\n<assistant>\n"]
    generations = [{"prompt": p, "response": gen.generate(p, max_new_tokens=120)} for p in prompts]
    metrics = {"campaign":"massive-private-learning-v1","language_scope":["Hindi","English"],
        "approved_seed_records_only":True,"pending_external_material_included":False,
        "split_counts":dict(split_counts),"training_language_counts":dict(languages),
        "tokenizer_vocab_size":tokenizer.vocab_size,
        "model_parameters":sum(p.numel() for p in gen.model.parameters()),
        "pretraining":pre,"supervised_training":sft,
        "pretraining_conversation_baseline":pretraining_baseline,
        "heldout_metrics":heldout,
        "supervised_heldout_loss_delta":supervised_loss_delta,
        "supervised_heldout_loss_change_pct":supervised_loss_change_pct,
        "supervised_stage_improved_heldout_loss":supervised_loss_delta < 0,
        "generation_smoke_tests":generations,"promotion_attempted":False,
        "production_changed":False,"gemini_removed":False}
    (out / "massive-learning-report.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
