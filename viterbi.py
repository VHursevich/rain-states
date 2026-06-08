from math import log, inf, isclose


def decode(initial, transition, emission, observations, *, allow_missing=False):
    states = sorted(initial)
    if not states:
        raise ValueError("empty model")

    def validate(row):
        if not all(0 <= v <= 1 for v in row.values()) or not isclose(
            sum(row.values()), 1
        ):
            raise ValueError("invalid probability row")

    validate(initial)
    for s in states:
        if set(transition[s]) != set(states):
            raise ValueError("transition keys")
        validate(transition[s])
        validate(emission[s])

    def lp(v):
        return log(v) if v else -inf

    back = []
    scores = {s: lp(initial[s]) for s in states}
    observations = iter(observations)
    count = 0
    for t, obs in enumerate(observations):
        count += 1
        if t:
            row = {}
            updated = {}
            for dst in states:
                candidates = {
                    src: scores[src] + lp(transition[src][dst]) for src in states
                }
                row[dst] = max(candidates, key=candidates.get)
                updated[dst] = candidates[row[dst]]
            back.append(row)
            scores = updated
        for s in states:
            if not (allow_missing and obs is None):
                scores[s] += lp(emission[s].get(obs, 0))
        if max(scores.values()) == -inf:
            raise ValueError(f"impossible observation at {t}")
    else:
        if not count:
            return [], 0.0
    end = max(scores, key=scores.get)
    path = [end]
    for row in reversed(back):
        path.append(row[path[-1]])
    return path[::-1], scores[end]
