"""Анализ сохранённых ответов на CPU без загрузки модели."""
import json
from pathlib import Path

from score import ANSWER_RE, extract_answer, is_correct, mcnemar_p


def read(path):
    with Path(path).open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def check(rows, ref):
    assert [r["id"] for r in rows] == [r["id"] for r in ref]
    assert all(r["answer"] == extract_answer(r["text"]) for r in rows)


def summarize(rows, ref, limit=None):
    correct = set()
    formatted = bare = multiple = 0
    for row, gold in zip(rows, ref, strict=True):
        text = row["text"][:limit]
        match = ANSWER_RE.search(text)
        if match:
            formatted += 1
            bare += not text[:match.start()].strip()
            multiple += len(ANSWER_RE.findall(text)) > 1
        if is_correct(text, gold["answer"]):
            correct.add(row["id"])
    print(limit, "chars:", len(correct), "correct,", formatted, "formatted,",
          bare, "bare,", multiple, "multiple")
    return correct


if __name__ == "__main__":
    dev = read("data/dev.jsonl")
    test = read("data/test_inputs.jsonl")
    scores = {}
    for name in ["base", "dpo"]:
        rows = read(f"dev_answers_{name}.jsonl")
        check(rows, dev)
        print(name)
        scores[name] = summarize(rows, dev)
        short = summarize(rows, dev, 300)
        print("lost", len(scores[name] - short), "gained", len(short - scores[name]))
        answers = read(f"test_answers_{name}.jsonl")
        check(answers, test[:len(answers)])
        print("test", len(answers), "/", len(test),
              "formatted", sum(r["answer"] is not None for r in answers))
    gains = scores["dpo"] - scores["base"]
    losses = scores["base"] - scores["dpo"]
    print("DPO only", sorted(gains), "base only", sorted(losses))
    print("McNemar p =", mcnemar_p(len(gains), len(losses)))
