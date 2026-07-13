from .inference import Model, normalize, infer
from collections import Counter
from math import fsum


def replace(old, counts):
    if not sum(counts.values()):
        return old.copy()
    return normalize({k: counts[k] for k in old})[0]


def train(model, sequences, steps=10):
    """Baum-Welch on independent sequences. Ignore missing emissions in the counts."""
    sequences = [tuple(seq) for seq in sequences]
    if steps < 0 or not sequences or not all(sequences):
        raise ValueError("supply nonempty sequences and nonnegative steps")
    trace = []
    states = list(model.initial)
    for step in range(steps + 1):
        starts = Counter()
        moves = {s: Counter() for s in states}
        emits = {s: Counter() for s in states}
        scores = []
        for observations in sequences:
            estimate = infer(model, observations)
            scores.append(estimate.log_likelihood)
            starts.update(estimate.posterior[0])
            for joint in estimate.edges:
                for (a, b), weight in joint.items():
                    moves[a][b] += weight
            for obs, marginal in zip(observations, estimate.posterior):
                if obs is not None:
                    for s, weight in marginal.items():
                        emits[s][obs] += weight
        trace.append(fsum(scores))
        if step == steps:
            break
        model = Model(
            replace(model.initial, starts),
            {s: replace(model.transition[s], moves[s]) for s in states},
            {s: replace(model.emission[s], emits[s]) for s in states},
        )
    return model, trace
