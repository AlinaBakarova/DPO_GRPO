import argparse
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import set_seed
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer

from predict import LIMIT, generate, load, prompt, read
from score import is_correct

N, K, SEED = 500, 4, 42
BETAS = {"dpo": 0.1, "dpo_beta": 0.3}


def reward(completions, answer, **kwargs):
    return [float(is_correct(text, ref)) for text, ref in zip(completions, answer, strict=True)]


def collect(model, tokenizer, rows):
    pairs = []
    for i in range(0, len(rows), 4):
        batch = rows[i:i + 4]
        texts, _ = generate(model, tokenizer, [r["prompt"] for r in batch], K)
        for j, row in enumerate(batch):
            group = texts[j*K:(j+1)*K]
            scores = reward(group, [row["answer"]] * K)
            if 1 in scores and 0 in scores:
                pairs.append(dict(prompt=row["prompt"], chosen=group[scores.index(1)],
                                  rejected=group[scores.index(0)]))
    if not pairs:
        raise ValueError("No mixed groups")
    print(len(pairs), "pairs")
    Path("pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))


def plot(history):
    points = [(x["step"], x["reward"]) for x in history if "reward" in x]
    steps, rewards = zip(*points)
    plt.plot(steps, rewards, alpha=0.35, label="Batch")
    plt.plot(steps, [sum(rewards[max(0, i-9):i+1]) / min(i+1, 10)
                     for i in range(len(rewards))], label="Rolling mean (10)")
    plt.xlabel("GRPO step")
    plt.ylabel("Mean reward")
    plt.legend()
    plt.savefig("reward_curve.png", bbox_inches="tight")
    plt.close()


def run(name):
    set_seed(SEED)
    start = time.perf_counter()
    gpu = torch.cuda.is_available()
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    model, tokenizer = load()
    if name in ("pairs", "grpo"):
        sample = random.Random(SEED).sample(read("data/train.jsonl"), N)
        rows = [dict(prompt=prompt(tokenizer, r["question"]), answer=r["answer"]) for r in sample]

    if name == "pairs":
        collect(model, tokenizer, rows)
    else:
        lora = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        common = dict(output_dir=name, num_train_epochs=1, learning_rate=5e-6,
                      fp16=gpu, bf16=False, seed=SEED, logging_steps=1,
                      save_strategy="no", report_to="none", gradient_checkpointing=True)
        init = dict(model=model, processing_class=tokenizer, peft_config=lora)
        if name == "grpo":
            config = GRPOConfig(**common, per_device_train_batch_size=2,
                                gradient_accumulation_steps=4, max_steps=N*K//8,
                                num_generations=K, max_completion_length=LIMIT,
                                beta=0.0, temperature=0.9, top_k=0, top_p=1.0)
            trainer = GRPOTrainer(**init, args=config, reward_funcs=reward,
                                  train_dataset=Dataset.from_list(rows))
        else:
            config = DPOConfig(**common, per_device_train_batch_size=1,
                               gradient_accumulation_steps=4, beta=BETAS[name], max_length=1024)
            trainer = DPOTrainer(**init, args=config, train_dataset=Dataset.from_list(read("pairs.jsonl")))
        trainer.train()
        trainer.model.save_pretrained(name)
        if name == "grpo":
            plot(trainer.state.log_history)
    if gpu:
        torch.cuda.synchronize()
    stats = dict(minutes=(time.perf_counter()-start)/60,
                 device=torch.cuda.get_device_name() if gpu else "CPU",
                 peak_GiB=torch.cuda.max_memory_allocated()/2**30 if gpu else None)
    Path(name + ".json").write_text(json.dumps(stats))
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pairs", *BETAS, "grpo"])
    run(parser.parse_args().stage)
