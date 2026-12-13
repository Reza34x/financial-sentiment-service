from pathlib import Path
from datasets import ClassLabel, Dataset

LABEL_NAMES = ["negative", "neutral", "positive"]  # fixed order: 0, 1, 2
DEFAULT_FILE = Path("data/FinancialPhraseBank-v1.0/Sentences_AllAgree.txt")


def _read_phrasebank(path: Path) -> Dataset:
    texts, labels = [], []
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # split on the last "@" so sentences containing "@" still parse
            text, label = line.rsplit("@", 1)
            texts.append(text.strip())
            labels.append(LABEL_NAMES.index(label.strip()))
    ds = Dataset.from_dict({"text": texts, "label": labels})
    return ds.cast_column("label", ClassLabel(names=LABEL_NAMES))


def load_splits(seed: int = 42, path: Path = DEFAULT_FILE) -> tuple[Dataset, Dataset, Dataset]:
    ds = _read_phrasebank(path)
    # 80% train, then split the remaining 20% evenly into validation and test
    first = ds.train_test_split(test_size=0.2, seed=seed, stratify_by_column="label")
    second = first["test"].train_test_split(test_size=0.5, seed=seed, stratify_by_column="label")
    return first["train"], second["train"], second["test"]


# print(ds)


