"""Run a bounded bilingual original-brain research candidate campaign."""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
from .candidate_pipeline import evaluate_v2_checkpoint
from .corpus import validate_corpus
from .generation_v2 import V2CheckpointGenerator
from .model_v2 import NovaV2Config
from .pretraining_v2 import PretrainingConfig, train_v2_pretraining
from .supervised_v2 import SupervisedTrainingConfig, train_v2_supervised
from .tokenizer import BPETokenizer

def main() -> None:
    source = Path("nova_core/original_brain/seed_conversations.jsonl")
    report = validate_corpus(source)
    if report.get("errors"):
        raise SystemExit("Seed corpus invalid: " + "; ".join(report["errors"][:10]))
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    counters: Counter[str] = Counter()
    prepared = []
    for row in records:
        item = dict(row)
        if item.get("approved_for_training") is True and item.get("split", "train") == "train":
            lang = item.get("language", "unknown")
            index = counters[lang]
            counters[lang] += 1
            if index % 10 == 0:
                item["split"] = "validation"
        prepared.append(item)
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
    heldout = evaluate_v2_checkpoint(
        dataset=dataset, checkpoint=str(out / "nova-massive-conversation.pt"),
        stage="conversation", batch_size=8, device="cpu",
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
        "pretraining":pre,"supervised_training":sft,"heldout_metrics":heldout,
        "generation_smoke_tests":generations,"promotion_attempted":False,
        "production_changed":False,"gemini_removed":False}
    (out / "massive-learning-report.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
