"""Токенизация по чат-шаблону с loss только на ответе ассистента."""

import torch
from torch.utils.data import Dataset

from swa.extraction.local import render_prompt

IGNORE_INDEX = -100


def encode_example(tokenizer, messages: list[dict[str, str]], max_length: int) -> dict:
    """Токены промпта получают метку -100; обучаются только JSON-ответ и конец реплики."""
    *prompt_messages, answer = messages
    if answer["role"] != "assistant":
        raise ValueError("the last message must be the assistant target")
    # Промпт формируется ровно так же, как при инференсе.
    prompt = tokenizer(render_prompt(tokenizer, prompt_messages), add_special_tokens=False)
    target = tokenizer(answer["content"], add_special_tokens=False)["input_ids"]
    target = target + [tokenizer.eos_token_id]
    input_ids = prompt["input_ids"] + target
    if len(input_ids) > max_length:
        # Усечение молча обрезало бы JSON, который модель должна выучить.
        raise ValueError(f"example has {len(input_ids)} tokens, max_length is {max_length}")
    labels = [IGNORE_INDEX] * len(prompt["input_ids"]) + target
    return {"input_ids": input_ids, "labels": labels}


class SFTDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_length: int):
        self.examples = [encode_example(tokenizer, r["messages"], max_length) for r in rows]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        return self.examples[index]


class PadCollator:
    """Паддинг справа для обучения до кратного `multiple`.

    Меньше разных форм тензоров — меньше кеширование графов и буферов на MPS.
    """

    def __init__(self, pad_token_id: int, multiple: int = 1):
        self.pad_token_id = pad_token_id
        self.multiple = multiple

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        longest = max(len(e["input_ids"]) for e in examples)
        width = -(-longest // self.multiple) * self.multiple

        def pad(key: str, value: int) -> torch.Tensor:
            return torch.tensor([e[key] + [value] * (width - len(e[key])) for e in examples])

        lengths = torch.tensor([len(e["input_ids"]) for e in examples])
        return {
            "input_ids": pad("input_ids", self.pad_token_id),
            "labels": pad("labels", IGNORE_INDEX),
            "attention_mask": (torch.arange(width)[None, :] < lengths[:, None]).long(),
        }
