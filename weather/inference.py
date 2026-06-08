from dataclasses import dataclass
from math import log, fsum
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


def infer(model, observations):
    """Scaled forward pass and pair posteriors, with rows indexed by time."""
    states = list(model.initial)
    filtered = []
    log_likelihood = 0.0
    prior = model.initial
    for obs in observations:
        posterior, z = normalize(
            {s: prior[s] * model.emission_at(s, obs) for s in states}
        )
        log_likelihood += log(z)
        filtered.append(posterior)
        prior = {
            s: fsum(posterior[a] * model.transition[a][s] for a in states)
            for s in states
        }
    if not filtered:
        return Estimate(0, [], [], [])
    # P(X_t | X_t+1, data through t) is independent of later observations.
    smooth = [filtered[-1]]
    edges = []
    for t in range(len(filtered) - 2, -1, -1):
        joint = {(a, b): 0.0 for a in states for b in states}
        for b in states:
            if not smooth[-1][b]:
                continue
            reverse, _ = normalize(
                {a: filtered[t][a] * model.transition[a][b] for a in states}
            )
            for a in states:
                joint[a, b] = reverse[a] * smooth[-1][b]
        edges.append(joint)
        smooth.append({a: fsum(joint[a, b] for b in states) for a in states})
    return Estimate(log_likelihood, filtered, smooth[::-1], edges[::-1])
