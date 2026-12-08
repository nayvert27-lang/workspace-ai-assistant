"""Дообучает классификатор guardrail и интентов явным циклом PyTorch.

    python -m training.classifier.train
    python -m training.classifier.train --from-scratch --output artifacts/guardrail-scratch
"""

import argparse
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer

from swa.guardrails.model import IntentClassifier
from training.classifier.data import Collator, JsonlDataset
from training.classifier.metrics import (
    classification_metrics,
    guardrail_metrics,
    pick_threshold,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="cointegrated/rubert-tiny2")
    p.add_argument("--from-scratch", action="store_true", help="random encoder weights")
    p.add_argument("--data", type=Path, default=Path("data/classifier"))
    p.add_argument("--output", type=Path, default=Path("artifacts/guardrail"))
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--encoder-lr", type=float, default=5e-5)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--max-fpr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--no-amp", action="store_true")
    return p.parse_args(argv)


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def autocast(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.float16)


def param_groups(model: IntentClassifier, args: argparse.Namespace) -> list[dict]:
    """Без weight decay для смещений и нормализаций; новая голова учится быстрее энкодера."""
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        lr = args.head_lr if name.startswith("head.") else args.encoder_lr
        decay = 0.0 if param.ndim == 1 else args.weight_decay
        groups.setdefault((lr, decay), []).append(param)
    return [{"params": p, "lr": lr, "weight_decay": wd} for (lr, wd), p in groups.items()]


def warmup_cosine(step: int, warmup: int, total: int) -> float:
    """Множитель LR: линейно 0 -> 1 за `warmup` шагов, затем косинус 1 -> 0."""
    if step < warmup:
        return (step + 1) / (warmup + 1)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def train_epoch(model, loader, optimizer, scheduler, scaler, device, amp, clip_norm) -> dict:
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss, seen, skipped = 0.0, 0, 0
    for batch, labels in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        with autocast(device, amp):
            logits = model(**batch)
            loss = loss_fn(logits, labels)

        # Масштабируем, чтобы малые fp16-градиенты не обнулялись; снимаем масштаб перед клиппингом,
        # иначе порог клиппинга применялся бы к масштабированным значениям.
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)

        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # Уменьшение масштаба означает inf/nan в градиентах и пропуск шага оптимизатора.
        if scaler.get_scale() < scale_before:
            skipped += 1
        else:
            scheduler.step()

        total_loss += loss.item() * labels.size(0)
        seen += labels.size(0)
    return {"loss": total_loss / seen, "skipped_steps": skipped}


@torch.inference_mode()
def predict(model, loader, device, amp) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    all_logits, all_labels = [], []
    for batch, labels in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast(device, amp):
            logits = model(**batch)
        all_logits.append(logits.float().cpu())
        all_labels.append(labels)
    logits, labels = torch.cat(all_logits), torch.cat(all_labels)
    loss = nn.functional.cross_entropy(logits, labels).item()
    return labels.numpy(), logits.softmax(dim=-1).numpy(), loss


@torch.inference_mode()
def cpu_latency_ms(model, tokenizer, texts: list[str], max_length: int) -> dict:
    """Задержка на одно сообщение с токенизацией, как её заплатит API."""
    model.cpu().eval()
    timings = []
    for i, text in enumerate(texts[:10] + texts):
        start = time.perf_counter()
        enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
        model(**enc).softmax(dim=-1)
        if i >= 10:  # прогрев
            timings.append((time.perf_counter() - start) * 1000)
    return {"p50": float(np.percentile(timings, 50)), "p95": float(np.percentile(timings, 95))}


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    amp = not args.no_amp and device.type != "cpu"
    names = json.loads((args.data / "labels.json").read_text())
    labels = [names[str(i)] for i in range(len(names))]
    injection_id = labels.index("prompt_injection")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.from_scratch:
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(args.model))
    else:
        encoder = AutoModel.from_pretrained(args.model)
    model = IntentClassifier(encoder, len(labels)).to(device)

    collate = Collator(tokenizer, args.max_length)
    datasets = {s: JsonlDataset(args.data / f"{s}.jsonl") for s in ("train", "val", "test")}
    loaders = {
        s: DataLoader(d, batch_size=args.batch_size, shuffle=s == "train", collate_fn=collate)
        for s, d in datasets.items()
    }

    total = len(loaders["train"]) * args.epochs
    warmup = int(total * args.warmup_ratio)
    optimizer = AdamW(param_groups(model, args))
    scheduler = LambdaLR(optimizer, lambda step: warmup_cosine(step, warmup, total))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    print(f"device={device} amp={amp} steps={total} warmup={warmup}")

    history, best = [], (-1.0, float("inf"))
    for epoch in range(1, args.epochs + 1):
        stats = train_epoch(model, loaders["train"], optimizer, scheduler, scaler,
                            device, amp, args.clip_norm)
        y, probs, val_loss = predict(model, loaders["val"], device, amp)
        val = classification_metrics(y, probs, injection_id)
        history.append({"epoch": epoch, "train": stats, "val_loss": val_loss, "val": val})
        print(f"epoch {epoch}: train_loss={stats['loss']:.4f} val_loss={val_loss:.4f} "
              f"val_f1={val['macro_f1']:.4f} val_auc={val['roc_auc_ovr']:.4f} "
              f"skipped={stats['skipped_steps']}")
        # Лучший macro F1; при равенстве выигрывает меньший loss.
        if (val["macro_f1"], -val_loss) > (best[0], -best[1]):
            best = (val["macro_f1"], val_loss)
            model.save(args.output)

    # Загружаем лучший чекпоинт. Порог подбирается только на val; test читается один раз.
    model = IntentClassifier.load(args.output, len(labels)).to(device)
    y_val, p_val, _ = predict(model, loaders["val"], device, amp)
    threshold = pick_threshold(y_val, p_val, injection_id, args.max_fpr)
    y, probs, _ = predict(model, loaders["test"], device, amp)
    hard = np.array([r["is_hard"] for r in datasets["test"].rows])

    report = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "history": history,
        "threshold": threshold,
        "test": classification_metrics(y, probs, injection_id),
        "test_hard": classification_metrics(y[hard], probs[hard], injection_id),
        "test_guardrail": guardrail_metrics(y, probs, injection_id, threshold),
        "cpu_latency_ms": cpu_latency_ms(
            model, tokenizer, [r["text"] for r in datasets["test"].rows[:200]], args.max_length
        ),
    }
    tokenizer.save_pretrained(args.output)
    (args.output / "guardrail.json").write_text(json.dumps(
        {"labels": labels, "injection_threshold": threshold, "max_length": args.max_length},
        indent=2,
    ))
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    for key in ("test", "test_hard", "test_guardrail", "cpu_latency_ms"):
        print(key, {k: round(v, 4) for k, v in report[key].items()})
    return report


if __name__ == "__main__":
    main()
