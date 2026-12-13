from sentiment.data import load_splits


def test_splits_have_expected_columns_and_labels():
    train, val, test = load_splits(seed=42)
    for split in (train, val, test):
        assert {"text", "label"} <= set(split.column_names)
        assert set(split["label"]) <= {0, 1, 2}


def test_splits_cover_dataset():
    train, val, test = load_splits(seed=42)
    assert len(train) + len(val) + len(test) == 2264