"""Энкодер и линейная голова, общие для обучения и работы сервиса."""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoConfig, AutoModel, PreTrainedModel

WEIGHTS = "model.safetensors"


class IntentClassifier(nn.Module):
    """Дискриминативное использование двунаправленного энкодера: одна метка на сообщение.

    Метка читается из [CLS].

    В отличие от декодера в стиле GPT, здесь нет каузальной маски и цикла генерации: каждый
    токен видит всё сообщение, а решение даёт один прямой проход.
    """

    def __init__(self, encoder: PreTrainedModel, num_labels: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(encoder.config.hidden_size, num_labels)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).last_hidden_state
        return self.head(self.dropout(hidden[:, 0]))

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.encoder.config.save_pretrained(directory)
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state, directory / WEIGHTS)

    @classmethod
    def load(cls, directory: Path, num_labels: int) -> "IntentClassifier":
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(directory))
        model = cls(encoder, num_labels)
        model.load_state_dict(load_file(directory / WEIGHTS))
        return model.eval()
