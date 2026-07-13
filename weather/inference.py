from dataclasses import dataclass
from math import log, fsum, exp, inf
from viterbi import decode


@dataclass(frozen=True)
class Model:
    initial: dict
    transition: dict
    emission: dict

    def __post_init__(self):
        if (
            not self.initial
            or self.transition.keys() != self.initial.keys()
            or self.emission.keys() != self.initial.keys()
        ):
            raise ValueError("state names must agree")
        symbols = next(iter(self.emission.values())).keys()
        if (
            not symbols
            or None in symbols
            or any(row.keys() != symbols for row in self.emission.values())
        ):
            raise ValueError("inconsistent observation alphabet")
        decode(self.initial, self.transition, self.emission, [])

    def emission_at(self, state, obs):
        if obs is None:
            return 1.0
        return self.emission[state].get(obs, 0.0)

    def best(self, observations):
        # Missing observations have a constant likelihood of one. Use the existing
        # decoder with a separate missing-data flag instead of adding an emission.
        return decode(
            self.initial,
            self.transition,
            self.emission,
            observations,
            allow_missing=True,
        )


@dataclass
class Estimate:
    log_likelihood: float
    filtered: list
    posterior: list
    edges: list


def normalize(row):
    total = fsum(row.values())
    if total <= 0:
        raise ValueError("zero probability observation sequence")
    return {key: v / total for key, v in row.items()}, total


def logsum(values):
    values = list(values)
    peak = max(values)
    if peak == -inf:
        return -inf
    return peak + log(fsum(exp(v - peak) for v in values))


def logprob(x):
    return log(x) if x else -inf


def infer(model, observations):
    """Keep conditional weights in log space until returning the public marginals."""
    states = list(model.initial)
    forward = []
    prior = {s: logprob(v) for s, v in model.initial.items()}
    moves = {
        s: {d: logprob(p) for d, p in row.items()}
        for s, row in model.transition.items()
    }
    likelihood = []
    for obs in observations:
        joint = {s: prior[s] + logprob(model.emission_at(s, obs)) for s in states}
        z = logsum(joint.values())
        if z == -inf:
            raise ValueError("zero probability observation sequence")
        likelihood.append(z)
        filtered = {s: v - z for s, v in joint.items()}
        forward.append(filtered)
        prior = {b: logsum(filtered[a] + moves[a][b] for a in states) for b in states}
    if not forward:
        return Estimate(0, [], [], [])
    smooth = [forward[-1]]
    edges = []
    for t in range(len(forward) - 2, -1, -1):
        joint = {(a, b): -inf for a in states for b in states}
        for b in states:
            if smooth[-1][b] == -inf:
                continue
            reverse = {a: forward[t][a] + moves[a][b] for a in states}
            z = logsum(reverse.values())
            for a in states:
                joint[a, b] = reverse[a] - z + smooth[-1][b]
        edges.append(joint)
        smooth.append({a: logsum(joint[a, b] for b in states) for a in states})

    def probabilities(rows):
        return [{s: exp(value) for s, value in row.items()} for row in rows]

    return Estimate(
        fsum(likelihood),
        probabilities(forward),
        probabilities(smooth[::-1]),
        probabilities(edges[::-1]),
    )
