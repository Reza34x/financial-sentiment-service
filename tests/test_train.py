import os

from sentiment.train import train_model


def test_train_saves_artifact_and_reports_metrics(tmp_path):
    out = tmp_path / "model"
    metrics = train_model(str(out), epochs=1)
    assert os.path.exists(out / "config.json")
    assert os.path.exists(out / "baseline.json")
    assert 0.0 <= metrics["test_f1_macro"] <= 1.0