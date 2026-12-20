from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from sentiment.data import LABEL_NAMES


class Predictor:
    def __init__(self, model_dir: str):
        path = Path(model_dir)
        if not (path / "model.safetensors").exists():
            raise FileNotFoundError(f"No trained model found in {model_dir}")
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.model.eval()

    def predict(self, text: str) -> dict:
        inputs = self.tokenizer(text, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()
        best = max(range(len(probs)), key=lambda i: probs[i])
        return {
            "label": LABEL_NAMES[best],
            "scores": {name: probs[i] for i, name in enumerate(LABEL_NAMES)},
        }