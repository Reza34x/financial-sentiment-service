import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import mlflow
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

    # checkpoints go to a temp dir so they never end up in the model folder or the Docker image
    args = TrainingArguments(
        output_dir=tempfile.mkdtemp(),
        num_train_epochs=epochs,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        seed=seed,
        report_to="none",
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

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment("financial-sentiment")
    with mlflow.start_run():
        mlflow.log_params(
            {"model": MODEL_NAME, "epochs": epochs, "lr": lr, "batch_size": batch_size, "seed": seed}
        )
        trainer.train()
        val_metrics = trainer.evaluate(val, metric_key_prefix="val")
        test_metrics = trainer.evaluate(test, metric_key_prefix="test")
        metrics = {
            "val_f1_macro": val_metrics["val_f1_macro"],
            "test_f1_macro": test_metrics["test_f1_macro"],
        }
        mlflow.log_metrics(metrics)

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # training label proportions, used later by the drift check
    counts = Counter(train["label"])
    total = sum(counts.values())
    baseline = {LABEL_NAMES[i]: counts[i] / total for i in range(len(LABEL_NAMES))}
    (Path(output_dir) / "baseline.json").write_text(json.dumps(baseline, indent=2))

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="models/distilbert-fpb")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    print(train_model(args.output, epochs=args.epochs))

