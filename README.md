# Was Wednesday wet?

You see people passing a station exit but cannot see the sky. You counted umbrellas on Monday and Tuesday. You missed Wednesday. Another umbrella appears on Thursday.

~~~sh
python3 -m weather inspect 'UU?U--U'
~~~

| Day | Seen | P(wet) so far | P(wet) after Sunday | Most likely path |
| --- | --- | ---: | ---: | --- |
| Tuesday | umbrella | .888 | .899 | wet |
| Wednesday | unknown | .700 | .754 | wet |
| Thursday | umbrella | .878 | .750 | wet |
| Friday | none | .222 | .134 | dry |

Try replacing Thursday's U with a dash. Wednesday's real-time estimate stays fixed. Its retrospective estimate changes. A question mark means no observation, whereas a dash means you saw a person without an umbrella.

## Three different questions

* Filtering conditions on observations up to and including that day. State weights are normalized in log space at each step. Adding log normalizers gives the sequence log likelihood.
* Smoothing walks backward using the filtered distributions and the next day's smoothed probabilities. It also recovers the joint posterior of each adjacent state pair.
* Viterbi keeps one best predecessor per state in log space. The most probable complete path can differ from choosing the likelier state independently each day. Its joint probability includes both observations and states.

The algorithms take O(TS²) time for T days and S states. Storing all pair marginals for training takes O(TS²) memory. The Python API accepts arbitrary named states and uses None for missing emissions.

## Estimate the parameters

~~~sh
python3 -m weather train samples/weeks.txt fitted.json --steps 5
python3 -m weather --model fitted.json inspect 'UU?U--U' --json
~~~

Each line starts an independent sequence. Baum–Welch accumulates expected starting states, transitions and emissions without connecting Sunday to the next Monday. Missing observations contribute no emission count. For sequences starting with a dash, use the argument separator as in `python3 -m weather inspect -- "-UU"`. An unvisited state keeps its old row. Supply a new output path.

These ten fictional weeks exercise the estimator. Rising likelihood on the training set does not establish predictive skill or even identify which latent state should mean wet. Initialization matters.

Run `python3 -m unittest` to check all 81 four-day observation patterns against exhaustive path probabilities, long-sequence scaling and learning with missing data. Python 3.10+ suffices.
