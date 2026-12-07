"""Client-side local LoRA training on instruction data."""
import torch
from torch.utils.data import DataLoader

from .data import PROMPT_FMT


def build_example(tokenizer, row, max_len=512):
    """指令微调样本;loss 只计 Response 部分。"""
    instr = row["instruction"] + (("\n" + row["input"]) if row.get("input") else "")
    prompt = PROMPT_FMT.format(instr=instr)
    full = prompt + row["output"]

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"][: max_len - 1]
    full_ids = full_ids + [tokenizer.eos_token_id]

    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
    labels = labels[: len(full_ids)]
    return {"input_ids": full_ids, "labels": labels}


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        pad = maxlen - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        attn.append([1] * len(b["input_ids"]) + [0] * pad)
    return (torch.tensor(input_ids), torch.tensor(labels), torch.tensor(attn))


def local_train(model, tokenizer, rows, epochs, batch_size, lr, device):
    examples = [build_example(tokenizer, r) for r in rows]
    dl = DataLoader(examples, batch_size=batch_size, shuffle=True, drop_last=False,
                    collate_fn=lambda b: collate(b, tokenizer.pad_token_id))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=0.0)
    model.train()
    losses = []
    for _ in range(epochs):
        for input_ids, labels, attn in dl:
            input_ids, labels, attn = (input_ids.to(device), labels.to(device),
                                       attn.to(device))
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(out.loss.item())
    return sum(losses) / max(len(losses), 1)
