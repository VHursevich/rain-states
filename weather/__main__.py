from pathlib import Path
import argparse, json
from dataclasses import asdict
from example import initial, transition, emission
from .learn import train
from .inference import Model, infer


def sequence(s):
    if not s or set(s) - set("U-?"):
        raise ValueError("allowed characters are U, - and ?")
    return [None if v == "?" else v for v in s]


def main():
    p = argparse.ArgumentParser(
        description="Infer the weather from umbrellas at a station exit"
    )
    p.add_argument("--model", type=Path)
    cmd = p.add_subparsers(dest="action", required=True)
    q = cmd.add_parser("inspect")
    q.add_argument("observations")
    q.add_argument("--json", action="store_true")
    t = cmd.add_parser("train")
    t.add_argument("file", type=Path)
    t.add_argument("output", type=Path)
    t.add_argument("--steps", type=int, default=10)
    a = p.parse_args()
    try:
        model = (
            Model(**json.loads(a.model.read_text()))
            if a.model
            else Model(initial, transition, emission)
        )
        if set(model.initial) != {"wet", "dry"}:
            raise ValueError("expected wet and dry states")
        if a.action == "train":
            data = [
                sequence(line.strip())
                for line in a.file.read_text().splitlines()
                if line.strip()
            ]
            model, trace = train(model, data, a.steps)
            with a.output.open("x") as f:
                json.dump(asdict(model), f, indent=2)
            print(json.dumps(dict(log_likelihood=trace)))
        else:
            x = sequence(a.observations)
            path, score = model.best(x)
            estimate = infer(model, x)
            if a.json:
                print(
                    json.dumps(
                        dict(
                            log_likelihood=estimate.log_likelihood,
                            best_path_log_probability=score,
                            path=path,
                            filtered=estimate.filtered,
                            posterior=estimate.posterior,
                        )
                    )
                )
                return
            print("day seen   wet so far   wet given all   best path")
            for i, state in enumerate(path):
                print(
                    f"{i + 1:3}   {a.observations[i]}        {estimate.filtered[i]['wet']:.3f}           {estimate.posterior[i]['wet']:.3f}   {state:>9}"
                )
            print("log likelihood", round(estimate.log_likelihood, 5))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
