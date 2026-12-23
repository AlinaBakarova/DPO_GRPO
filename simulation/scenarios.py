"""Условные сценарии. Модель Qwen не запускается."""
import csv
import json
from math import comb
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def read(name):
    with (root / name).open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


with (root / "experiments.csv").open() as f:
    accuracy = {r["name"]: float(r["dev_accuracy"]) for r in csv.DictReader(f)}

n = len(read("dev_answers_base.jsonl"))
base, dpo = (round(n * accuracy[k]) for k in ("base", "dpo"))
changed = 7  # Число расхождений по правильности между базой и DPO из report.md.

print("Сценарии, без запуска GRPO")
for q in (0.3, 0.5, 0.7):
    # Из changed изменений k исправлений и changed - k новых ошибок.
    outcomes = [(base + 2*k - changed, comb(changed, k) * q**k * (1-q)**(changed-k))
                for k in range(changed + 1)]
    expected = sum(count * prob for count, prob in outcomes)
    better = sum(prob for count, prob in outcomes if count > dpo)
    print(f"q={q:.0%}, средняя точность {expected/n:.2%}, выше DPO {better:.2%}")

partial = read("test_answers_dpo.jsonl")
test = read("test_answers_base.jsonl")
assert [r["id"] for r in partial] == [r["id"] for r in test[:len(partial)]]
formatted = sum(r["answer"] is not None for r in partial)
remaining = len(test) - len(partial)
print(f"Формат DPO при сохранении частоты: {formatted/len(partial):.2%}")
print(f"Верхняя граница: {(formatted + remaining)/len(test):.2%}")
print(f"Минуты T4 по ориентирам курса: {250*21/60 + (300+len(test)+remaining)/46:.1f}")
