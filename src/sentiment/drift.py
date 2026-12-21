import math
from collections import Counter

from sentiment.data import LABEL_NAMES

EPS = 1e-6  # avoids log(0) when a label is missing from one side
DRIFT_THRESHOLD = 0.2  # common convention: above 0.2 means a significant shift


def population_stability_index(expected: dict[str, float], actual: dict[str, float]) -> float:
    psi = 0.0
    for name in LABEL_NAMES:
        e = expected.get(name, 0.0) + EPS
        a = actual.get(name, 0.0) + EPS
        psi += (a - e) * math.log(a / e)
    return psi


def drift_report(baseline: dict[str, float], recent_labels: list[str], min_samples: int = 50) -> dict:
    if len(recent_labels) < min_samples:
        return {"status": "insufficient_data"}

    counts = Counter(recent_labels)
    total = len(recent_labels)
    actual = {name: counts.get(name, 0) / total for name in LABEL_NAMES}
    psi = population_stability_index(baseline, actual)
    status = "drift" if psi > DRIFT_THRESHOLD else "ok"
    return {"status": status, "psi": psi}