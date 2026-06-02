from itertools import product
from math import log
import unittest
from viterbi import decode
from example import initial, transition, emission


class Paths(unittest.TestCase):
    def test_best(self):
        obs = "U--UU"

        def joint(path):
            p = initial[path[0]]
            for x, y in zip(path, path[1:]):
                p *= transition[x][y]
            for x, y in zip(path, obs):
                p *= emission[x][y]
            return log(p)

        path, score = decode(initial, transition, emission, obs)
        self.assertAlmostEqual(
            score, max(map(joint, product(initial, repeat=len(obs))))
        )
        self.assertAlmostEqual(score, joint(path))

    def test_unknown(self):
        self.assertRaises(ValueError, decode, initial, transition, emission, "?")

    def test_empty(self):
        self.assertEqual(decode(initial, transition, emission, []), ([], 0))
