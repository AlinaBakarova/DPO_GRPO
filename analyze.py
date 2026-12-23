"""Анализ сохранённых ответов на CPU без загрузки модели."""
import argparse
import csv
import json
from pathlib import Path

from score import ANSWER_RE, extract_answer, is_correct, mcnemar_p


def read(path):
    with Path(path).open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def check(rows, ref):
    assert [r["id"] for r in rows] == [r["id"] for r in ref]
    assert all(r["answer"] == extract_answer(r["text"]) for r in rows)


def summarize(rows, ref):
    correct = set()
    formatted = bare = multiple = 0
    for row, gold in zip(rows, ref, strict=True):
        text = row["text"]
        match = ANSWER_RE.search(text)
        if match:
            formatted += 1
            bare += not text[:match.start()].strip()
            multiple += len(ANSWER_RE.findall(text)) > 1
        if is_correct(text, gold["answer"]):
            correct.add(gold["id"])
    print(len(correct), "correct,", formatted, "formatted,",
          bare, "bare,", multiple, "multiple")
    return correct


def qwen_tokenizer(archive):
    """Read only the packed vocabulary. No JavaScript is executed."""
    import base64
    import hashlib
    import tarfile

    import brotli
    from tokenizers import Tokenizer

    digest = hashlib.sha256(Path(archive).read_bytes()).hexdigest()
    if digest != "7c4c6fe383e88509e05ad4c9fcd9b5dc7ef19612a447304522a6305f21e51226":
        raise ValueError("Expected @cyberlangke/tokkit-qwen 1.11.0")
    with tarfile.open(archive) as package:
        raw = package.extractfile("package/dist/generated/qwen3_5.js").read()
    asset = json.loads(brotli.decompress(base64.b64decode(raw.split(b'"')[1])))
    vocab, pairs = asset["v"], asset["mi"]
    merges = [[vocab[a], vocab[b]] for a, b in zip(pairs[::2], pairs[1::2], strict=True)]
    model = dict(type="BPE", vocab={s: i for i, s in enumerate(vocab)}, merges=merges)
    config = dict(model=model, added_tokens=asset["a"], normalizer=asset["n"],
                  pre_tokenizer=asset["p"], decoder=asset["d"])
    return Tokenizer.from_str(json.dumps(config))


def ablate(tokenizer, rows, dev, full, expected_length):
    texts = [r["text"] for r in rows]
    sequences = [enc.ids for enc in tokenizer.encode_batch(texts, add_special_tokens=False)]
    assert tokenizer.decode_batch(sequences) == texts
    assert max(map(len, sequences)) <= 256
    delta = sum(map(len, sequences)) - round(expected_length * len(rows))
    print("Token count difference vs generation:", delta)
    assert abs(delta) <= 1
    for limit in (64, 128, 192, 256):
        prefixes = [ids[:limit] for ids in sequences]
        truncated = [dict(text=t) for t in tokenizer.decode_batch(prefixes)]
        print(limit, "tokens, mean", round(sum(map(len, prefixes)) / len(rows), 2))
        correct = summarize(truncated, dev)
        print("lost", len(full - correct), "gained", len(correct - full))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", help="Путь к архиву tokkit-qwen-1.11.0.tgz")
    args = parser.parse_args()
    if args.tokenizer:
        tokenizer = qwen_tokenizer(args.tokenizer)
        with open("experiments.csv") as f:
            lengths = {r["name"]: float(r["mean_answer_tokens"]) for r in csv.DictReader(f)}

    dev = read("data/dev.jsonl")
    test = read("data/test_inputs.jsonl")
    scores = {}
    for name in ["base", "dpo"]:
        rows = read(f"dev_answers_{name}.jsonl")
        check(rows, dev)
        print(name)
        scores[name] = summarize(rows, dev)
        if args.tokenizer:
            ablate(tokenizer, rows, dev, scores[name], lengths[name])
        answers = read(f"test_answers_{name}.jsonl")
        check(answers, test[:len(answers)])
        print("test", len(answers), "/", len(test),
              "formatted", sum(r["answer"] is not None for r in answers))
    gains = scores["dpo"] - scores["base"]
    losses = scores["base"] - scores["dpo"]
    print("DPO only", sorted(gains), "base only", sorted(losses))
    print("McNemar p =", mcnemar_p(len(gains), len(losses)))
