"""MMLU 评测:0-shot loglikelihood 多选(轻量 harness,分层抽样子集)。"""
import os
import random

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch

LETTERS = ["A", "B", "C", "D"]


def load_mmlu(n=300, seed=42):
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="validation")
    rows = list(ds)
    rng = random.Random(seed)
    by_subj = {}  # 按学科分层抽样,覆盖面更稳
    for r in rows:
        by_subj.setdefault(r["subject"], []).append(r)
    per = max(1, n // len(by_subj))
    out = []
    for subj, rs in sorted(by_subj.items()):
        rng.shuffle(rs)
        out.extend(rs[:per])
    rng.shuffle(out)
    return out[:n]


def build_prompt(r):
    body = (f"The following are multiple choice questions (with answers) "
            f"about {r['subject']}.\n\n{r['question']}\n")
    body += "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, r["choices"]))
    return body + "\nAnswer:"


@torch.no_grad()
def mmlu_accuracy(model, tokenizer, device, n=300, batch_size=16, seed=42):
    rows = load_mmlu(n=n, seed=seed)
    cand = [tokenizer(f" {L}", add_special_tokens=False)["input_ids"][0]
            for L in LETTERS]
    correct = 0
    tokenizer.padding_side = "left"
    model.eval()
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        enc = tokenizer([build_prompt(r) for r in batch], return_tensors="pt",
                        padding=True, add_special_tokens=False)
        out = model(input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device))
        logits = out.logits[:, -1]  # 下一 token 分布
        for j, r in enumerate(batch):
            pred = LETTERS[int(logits[j, cand].argmax())]
            correct += int(pred == LETTERS[r["answer"]])
    tokenizer.padding_side = "right"
    return correct / len(rows), len(rows)
