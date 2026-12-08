"""LoRA SFT для структурированного извлечения явным циклом PyTorch.

    python -m training.lora.train
"""

import argparse
import json
import math
import random
import time
from itertools import batched
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from swa.extraction.local import DEFAULT_BASE_MODEL, resolve_device
from training.classifier.train import warmup_cosine
from training.lora.data import IGNORE_INDEX, PadCollator, SFTDataset


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--data", type=Path, default=Path("data/extraction"))
    p.add_argument("--output", type=Path, default=Path("artifacts/lora"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--max-length", type=int, default=768)
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--limit", type=int, help="use only N examples per split (smoke test)")
    p.add_argument("--max-minutes", type=float, help="stop training early and save")
    p.add_argument("--save-every", type=int, default=10, help="optimizer steps")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def read_rows(path: Path, limit: int | None) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f][:limit]


def summed_loss(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Кросс-энтропия, просуммированная по целевым токенам: токен t берётся с позиции t-1."""
    logits = model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
    ).logits
    return nn.functional.cross_entropy(
        logits[:, :-1].float().flatten(0, 1),
        batch["labels"][:, 1:].flatten(),
        ignore_index=IGNORE_INDEX,
        reduction="sum",
    )


def target_tokens(batch: dict[str, torch.Tensor]) -> int:
    return int((batch["labels"][:, 1:] != IGNORE_INDEX).sum())


def accumulation_step(model, window, device) -> tuple[float, int]:
    """Обратный проход по окну микро-батчей, эквивалентный одному большому батчу.

    Деление на общее число токенов в окне (а не усреднение средних по батчам) даёт каждому
    целевому токену одинаковый вес, в том числе в коротком последнем окне.
    """
    total_tokens = sum(target_tokens(b) for b in window)
    total_loss = 0.0
    for batch in window:
        loss = summed_loss(model, {k: v.to(device) for k, v in batch.items()})
        (loss / total_tokens).backward()
        total_loss += loss.item()
    return total_loss, total_tokens


@torch.inference_mode()
def evaluate_loss(model, loader, device) -> float:
    model.eval()
    loss, tokens = 0.0, 0
    for batch in loader:
        loss += summed_loss(model, {k: v.to(device) for k, v in batch.items()}).item()
        tokens += target_tokens(batch)
    return loss / tokens


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    datasets = {
        s: SFTDataset(read_rows(args.data / f"{s}.jsonl", args.limit), tokenizer, args.max_length)
        for s in ("train", "val")
    }
    collate = PadCollator(tokenizer.pad_token_id, multiple=32)
    train_loader = DataLoader(datasets["train"], args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(datasets["val"], args.batch_size, collate_fn=collate)

    # Замороженные базовые веса в bfloat16 и адаптеры в float32: масштабирование loss не нужно.
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )).to(device)
    model.print_trainable_parameters()
    trainable = [p for p in model.parameters() if p.requires_grad]

    steps = math.ceil(len(train_loader) / args.accumulation) * args.epochs
    warmup = max(1, steps // 10)
    optimizer = AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = LambdaLR(optimizer, lambda s: warmup_cosine(s, warmup, steps))
    print(f"device={device} dtype={dtype} optimizer_steps={steps}")

    history, best, step, start = [], float("inf"), 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss, epoch_tokens = 0.0, 0
        for window in batched(train_loader, args.accumulation):
            optimizer.zero_grad(set_to_none=True)
            loss, tokens = accumulation_step(model, window, device)
            torch.nn.utils.clip_grad_norm_(trainable, args.clip_norm)
            optimizer.step()
            scheduler.step()
            step += 1
            epoch_loss, epoch_tokens = epoch_loss + loss, epoch_tokens + tokens
            if device.type == "mps":
                torch.mps.empty_cache()  # унифицированная память: возвращаем кешированные буферы
            out_of_time = args.max_minutes and time.time() - start > args.max_minutes * 60
            if step % args.save_every == 0 or out_of_time:
                model.save_pretrained(args.output)
                tokenizer.save_pretrained(args.output)
            if step % 5 == 0:
                print(f"step {step}/{steps} loss={loss / tokens:.4f} "
                      f"elapsed={time.time() - start:.0f}s", flush=True)
            if out_of_time:
                break
        val_loss = evaluate_loss(model, val_loader, device)
        history.append({"epoch": epoch, "steps": step,
                        "train_loss": epoch_loss / epoch_tokens,
                        "val_loss": val_loss})
        print(f"epoch {epoch}: train_loss={epoch_loss / epoch_tokens:.4f} "
              f"val_loss={val_loss:.4f}", flush=True)
        if val_loss < best:
            best = val_loss
            model.save_pretrained(args.output)  # только веса адаптера и конфигурация
            tokenizer.save_pretrained(args.output)
        if out_of_time:
            break

    report = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "history": history,
        "train_seconds": time.time() - start,
    }
    (args.output / "training.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
