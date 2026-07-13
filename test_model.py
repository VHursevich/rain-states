from itertools import product
from math import exp, prod, isfinite
from weather.inference import Model, infer
from weather.learn import train
from weather.__main__ import sequence
from example import initial, transition, emission
import unittest

MODEL = Model(initial, transition, emission)


class Inference(unittest.TestCase):
    def test_enumeration(self):
        for obs in product(("U", "-", None), repeat=4):

            def probability(path):
                likelihood = prod(MODEL.emission_at(s, o) for s, o in zip(path, obs))
                return (
                    likelihood
                    * initial[path[0]]
                    * prod(transition[a][b] for a, b in zip(path, path[1:]))
                )

            paths = {p: probability(p) for p in product(initial, repeat=4)}
            total = sum(paths.values())
            est = infer(MODEL, obs)
            self.assertAlmostEqual(exp(est.log_likelihood), total)
            self.assertAlmostEqual(exp(MODEL.best(obs)[1]), max(paths.values()))
            for t, p in enumerate(est.posterior):
                self.assertAlmostEqual(
                    p["wet"], sum(w for x, w in paths.items() if x[t] == "wet") / total
                )
            for t, joint in enumerate(est.edges):
                for pair, p in joint.items():
                    self.assertAlmostEqual(
                        p,
                        sum(w for x, w in paths.items() if x[t : t + 2] == pair)
                        / total,
                    )

    def test_no_future_filtering(self):
        a = infer(MODEL, sequence("UU?U"))
        b = infer(MODEL, sequence("UU?-"))
        self.assertEqual(a.filtered[:3], b.filtered[:3])
        self.assertNotEqual(a.posterior[2], b.posterior[2])

    def test_underflow(self):
        est = infer(MODEL, "U-" * 2500)
        self.assertTrue(isfinite(est.log_likelihood))
        self.assertLess(est.log_likelihood, -1000)
        self.assertAlmostEqual(sum(est.posterior[12].values()), 1)

    def test_impossible(self):
        with self.assertRaises(ValueError):
            infer(MODEL, "X")

    def test_absence(self):
        est = infer(MODEL, [None] * 5)
        self.assertAlmostEqual(est.log_likelihood, 0)
        self.assertAlmostEqual(est.posterior[0]["wet"], initial["wet"])

    def test_training(self):
        sequences = [sequence(x) for x in ("UU-U", "??U-", "-UUU-U", "----")]
        trained, scores = train(MODEL, sequences, 20)
        self.assertTrue(all(b + 1e-10 >= a for a, b in zip(scores, scores[1:])))
        self.assertNotEqual(trained.initial, initial)

    def test_boundaries(self):
        trained, _ = train(MODEL, [["U"], ["-"]], 2)
        self.assertEqual(trained.transition, transition)

    def test_unreachable(self):
        m = Model(
            {"a": 1, "b": 0},
            {"a": {"a": 1, "b": 0}, "b": {"a": 0, "b": 1}},
            {"a": {"0": 1}, "b": {"0": 1}},
        )
        self.assertEqual(infer(m, "000").posterior[1]["a"], 1)

    def test_empty_model(self):
        with self.assertRaises(ValueError):
            Model({}, {}, {})


class RarePath(unittest.TestCase):
    def test_only_rare_path_survives(self):
        from math import log

        m = Model(
            {"w": 0.5, "d": 0.5},
            {"w": {"w": 1, "d": 0}, "d": {"d": 1, "w": 0}},
            {"w": {"U": 1, "-": 0}, "d": {"U": 0.1, "-": 0.9}},
        )
        result = infer(m, "U" * 400 + "-")
        self.assertAlmostEqual(
            result.log_likelihood, log(0.5) + 400 * log(0.1) + log(0.9)
        )
        self.assertAlmostEqual(result.posterior[0]["d"], 1.0)

    def test_generators(self):
        samples = ["UU", "U-"]
        self.assertEqual(
            train(MODEL, (iter(s) for s in samples), 2), train(MODEL, samples, 2)
        )
