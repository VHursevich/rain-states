from viterbi import decode

initial = {"wet": 0.4, "dry": 0.6}
transition = {"wet": {"wet": 0.75, "dry": 0.25}, "dry": {"wet": 0.3, "dry": 0.7}}
emission = {"wet": {"U": 0.9, "-": 0.1}, "dry": {"U": 0.2, "-": 0.8}}
if __name__ == "__main__":
    observations = "UU-U--U"
    path, score = decode(initial, transition, emission, observations)
    for i, (obs, state) in enumerate(zip(observations, path), 1):
        print(i, obs, state)
    print(f"log probability {score:.4f}")
