import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from score import extract_answer

MODEL = "Qwen/Qwen3.5-0.8B"
LIMIT = 256


def read(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f]


def load(adapter="none"):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    if adapter != "none":
        model = PeftModel.from_pretrained(model, adapter)
    return model.to("cuda" if torch.cuda.is_available() else "cpu"), tokenizer


def prompt(tokenizer, question):
    instruction = ("Solve briefly. Show the calculations step by step, one equation per line. "
                   "Finish with a separate line: #### <number> (no units).\n")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction + question}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


@torch.inference_mode()
def generate(model, tokenizer, prompts, k=1):
    model.eval()
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False,
                       return_tensors="pt").to(model.device)
    sampling = dict(temperature=0.9, top_p=1.0, top_k=0) if k > 1 else {}
    with torch.autocast("cuda", dtype=torch.float16, enabled=model.device.type == "cuda"):
        ids = model.generate(**inputs, max_new_tokens=LIMIT, do_sample=k > 1,
                             num_beams=1, num_return_sequences=k,
                             pad_token_id=tokenizer.pad_token_id, **sampling)
    ids = ids[:, inputs.input_ids.shape[1]:]
    texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
    lengths = (~torch.isin(ids, torch.tensor(tokenizer.all_special_ids, device=ids.device))).sum(1)
    return texts, lengths.tolist()


def predict(adapter, rows, output):
    model, tokenizer = load(adapter)
    total = formatted = 0
    with Path(output).open("w", encoding="utf8") as f:
        for i in range(0, len(rows), 16):
            batch = rows[i:i + 16]
            texts, lengths = generate(model, tokenizer, [prompt(tokenizer, r["question"]) for r in batch])
            total += sum(lengths)
            for row, text in zip(batch, texts, strict=True):
                answer = extract_answer(text)
                formatted += answer is not None
                f.write(json.dumps(dict(id=row["id"], text=text, answer=answer)) + "\n")
    print(output, "formatted:", formatted, "/", len(rows))
    return total / len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("adapter", "input", "output"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    predict(args.adapter, read(args.input), args.output)
