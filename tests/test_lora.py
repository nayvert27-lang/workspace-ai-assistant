import torch

from training.lora.data import IGNORE_INDEX, PadCollator, encode_example


class CharTokenizer:
    eos_token_id = 1

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"


def test_only_the_assistant_target_is_labelled():
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "{}"}]
    ex = encode_example(CharTokenizer(), messages, max_length=100)
    learned = [t for t in ex["labels"] if t != IGNORE_INDEX]
    assert learned == [ord("{"), ord("}"), 1]
    assert ex["input_ids"][-3:] == learned


def test_padding_is_ignored_by_the_loss():
    batch = PadCollator(0)([
        {"input_ids": [5, 6, 7], "labels": [-100, 6, 7]},
        {"input_ids": [5], "labels": [5]},
    ])
    assert batch["labels"][1, 1:].tolist() == [IGNORE_INDEX] * 2
    assert torch.equal(batch["attention_mask"], torch.tensor([[1, 1, 1], [1, 0, 0]]))
