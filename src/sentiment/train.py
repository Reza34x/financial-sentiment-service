import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from sentiment.data import LABEL_NAMES, load_splits

MODEL_NAME = "distilbert-base-uncased"
RUNS_DIR = "runs/financial-sentiment"  # view with: tensorboard --logdir runs


def _macro_f1(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"f1_macro": f1_score(labels, preds, average="macro")}


def train_model(output_dir, epochs=3, lr=2e-5, batch_size=16, seed=42):
    train, val, test = load_splits(seed=seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128)

    train, val, test = (
        s.map(tokenize, batched=True, remove_columns=["text"]) for s in (train, val, test)
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_NAMES),
        id2label=dict(enumerate(LABEL_NAMES)),
        label2id={name: i for i, name in enumerate(LABEL_NAMES)},
    )

 # checkpoints and TensorBoard logs both live under runs/, which is git-ignored
    args = TrainingArguments(
        output_dir=f"{RUNS_DIR}/checkpoints",
        logging_steps=50,
        num_train_epochs=epochs,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        seed=seed,
        report_to="tensorboard",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train,
        eval_dataset=val,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=_macro_f1,
    )

    trainer.train()
    val_metrics = trainer.evaluate(val, metric_key_prefix="val")
    test_metrics = trainer.evaluate(test, metric_key_prefix="test")
    metrics = {
        "val_f1_macro": val_metrics["val_f1_macro"],
        "test_f1_macro": test_metrics["test_f1_macro"],
    }

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # training label proportions, used later by the drift check
    counts = Counter(train["label"])
    total = sum(counts.values())
    baseline = {LABEL_NAMES[i]: counts[i] / total for i in range(len(LABEL_NAMES))}
    out = Path(output_dir)
    (out / "baseline.json").write_text(json.dumps(baseline, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="models/distilbert-fpb")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    print(train_model(args.output, epochs=args.epochs))