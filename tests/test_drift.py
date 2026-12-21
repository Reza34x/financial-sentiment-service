from sentiment.drift import drift_report, population_stability_index

BASE = {"negative": 0.3, "neutral": 0.4, "positive": 0.3}


def test_identical_distributions_have_zero_psi():
    assert abs(population_stability_index(BASE, BASE)) < 1e-9


def test_shifted_distribution_flags_drift():
    recent = ["positive"] * 80 + ["negative"] * 10 + ["neutral"] * 10
    assert drift_report(BASE, recent)["status"] == "drift"


def test_too_few_samples_reports_insufficient_data():
    assert drift_report(BASE, ["positive"] * 5) == {"status": "insufficient_data"}

