import argparse
import csv
import json
from pathlib import Path

from predict import predict, read
from score import ANSWER_RE, is_correct
from train import K, N

NAMES = ["base", "dpo", "dpo_beta", "grpo"]


def evaluate(name):
    rows = read("data/dev.jsonl")
    output = f"dev_answers_{name}.jsonl"
    length = predict("none" if name == "base" else name, rows, output)
    correct = bare = 0
    for row, pred in zip(rows, read(output), strict=True):
        assert row["id"] == pred["id"]
        correct += is_correct(pred["text"], row["answer"])
        match = ANSWER_RE.search(pred["text"])
        bare += bool(match and not pred["text"][:match.start()].strip())
    print("Answers starting with a numeric result after ####:", bare, "/", len(rows))

    minutes = 0
    if name != "base":
        minutes = json.loads(Path(name + ".json").read_text())["minutes"]
    method = "dpo" if name == "dpo_beta" else name
    result = dict(name=name, method=method, generations=0 if name == "base" else N*K,
                  train_minutes=minutes, dev_accuracy=correct/len(rows), mean_answer_tokens=length)
    print(result)
    path = Path("experiments.csv")
    results = {}
    if path.exists():
        with path.open() as f:
            results = {r["name"]: r for r in csv.DictReader(f)}
    results[name] = result
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=NAMES)
    evaluate(parser.parse_args().name)
