# A week of umbrellas

Imagine watching a station exit without a view of the sky. Each day you record whether somebody carries an umbrella. A wet day tends to follow a wet day, so the best explanation of Tuesday can depend on Wednesday.

Run `python3 example.py` for the seven-day observation sequence. The example uses invented transition and observation probabilities.

`decode(initial, transition, emission, observations)` accepts dictionaries keyed by state names and returns the most likely complete state path and its natural log probability. Zero probability is a forbidden event. The decoder uses log scores and backpointers. For T observations and S states it needs O(TS²) time and O(TS) storage.

Run `python3 -m unittest` to compare against all paths for a short observation string.
