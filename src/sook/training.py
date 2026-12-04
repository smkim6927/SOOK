"""Supervise the selection head against gold IDs on the synthetic training split."""
import math
from random import Random

from sook.models import FEATURES, TemporalGate, candidate_features


def train(episodes, seed=911, epochs=18, on_epoch=None):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    examples = []
    for episode in episodes:
        if episode.split != "train" or episode.source != "timelinegen":
            raise ValueError("fit takes only the TimelineGen training split")
        for probe in episode.probes:
            visible = [r for r in episode.records if r.recorded_at <= probe.query.known_at]
            for record, features in candidate_features(visible, probe.query):
                examples.append((features, float(record.memory_id == probe.gold_id)))
    if not examples:
        raise ValueError("empty training split")
    rng = Random(seed)
    model = TemporalGate([0.] * len(FEATURES))
    for epoch in range(epochs):
        rng.shuffle(examples)
        rate = 0.08 / (1 + 0.12 * epoch)
        loss = 0.
        for features, target in examples:
            p = model.probability(features)
            if on_epoch is not None:
                loss -= math.log(max(1e-15, p if target else 1. - p))
            delta = rate * (target - p)
            for i, feature in enumerate(features):
                model.weights[i] += delta * feature
        if on_epoch is not None:
            on_epoch(epoch + 1, loss / len(examples), rate, len(examples))
    return model
