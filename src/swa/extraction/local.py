"""Локальный инференс декодера (при необходимости с LoRA-адаптером) на cuda, mps или cpu."""

import threading
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def render_prompt(tokenizer, messages: list[dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class LocalBackend:
    """Жадная генерация декодером. На один экземпляр — одна генерация одновременно."""

    def __init__(
        self,
        base_model: str = DEFAULT_BASE_MODEL,
        adapter_dir: Path | None = None,
        device: str = "auto",
        max_new_tokens: int = 160,
        repetition_penalty: float = 1.0,
    ):
        self.device = resolve_device(device)
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        dtype = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype)
        if adapter_dir is not None:
            from peft import PeftModel

            # Слияние убирает дополнительные матричные умножения LoRA при инференсе.
            model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
        self.model = model.to(self.device).eval()
        self.name = "local-lora" if adapter_dir else "local-base"
        self._lock = threading.Lock()

    @torch.inference_mode()
    def generate(self, messages: list[dict[str, str]]) -> str:
        prompt = render_prompt(self.tokenizer, messages)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = inputs.to(self.device)
        with self._lock:
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=self.repetition_penalty,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)
