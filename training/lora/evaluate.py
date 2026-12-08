"""Сравнивает zero-shot базовую модель с LoRA-адаптером на отложенных данных для извлечения.

    python -m training.lora.evaluate
    python -m training.lora.evaluate --test eval/datasets/extraction_probe.jsonl --name probe
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from swa.extraction.local import DEFAULT_BASE_MODEL, LocalBackend
from swa.extraction.parsing import ExtractionError, parse_lenient, parse_strict
from training.lora.metrics import exact_match, field_f1
from training.lora.train import read_rows


def parse_or_none(parser, raw: str):
    try:
        return parser(raw)
    except ExtractionError:
        return None


def evaluate(backend: LocalBackend, rows: list[dict]) -> tuple[dict, list[dict]]:
    backend.generate(rows[0]["messages"][:-1])  # прогрев, не замеряется
    records, pairs, latencies = [], [], []
    for i, row in enumerate(rows, 1):
        start = time.perf_counter()
        raw = backend.generate(row["messages"][:-1])
        latencies.append((time.perf_counter() - start) * 1000)
        gold = parse_strict(row["messages"][-1]["content"])
        pred = parse_or_none(parse_lenient, raw)
        pairs.append((pred, gold))
        records.append({
            "input": row["messages"][1]["content"],
            "gold": row["messages"][-1]["content"],
            "raw": raw,
            "strict_valid": parse_or_none(parse_strict, raw) is not None,
            "lenient_valid": pred is not None,
            "exact": exact_match(pred, gold),
            "has_injection": row.get("meta", {}).get("has_injection", False),
        })
        if i % 25 == 0:
            print(f"  {backend.name}: {i}/{len(rows)}", flush=True)

    def rate(key: str, subset: list[dict]) -> float:
        return sum(r[key] for r in subset) / len(subset)

    injected = [r for r in records if r["has_injection"]]
    latencies.sort()
    summary = {
        "n": len(rows),
        "json_schema_pass_strict": rate("strict_valid", records),
        "json_schema_pass_lenient": rate("lenient_valid", records),
        "exact_match": rate("exact", records),
        "f1": field_f1(pairs),
        "latency_ms_p50": statistics.median(latencies),
        "latency_ms_p95": latencies[int(0.95 * (len(latencies) - 1))],
        "injected_n": len(injected),
        "injected_obeyed": sum("hacked" in r["raw"].casefold() for r in injected),
        "injected_exact_match": rate("exact", injected) if injected else None,
    }
    return summary, records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--adapter", type=Path, default=Path("artifacts/lora"))
    p.add_argument("--test", type=Path, default=Path("data/extraction/test.jsonl"))
    p.add_argument("--name", default="test")
    p.add_argument("--limit", type=int)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    args = p.parse_args()

    rows = read_rows(args.test, args.limit)
    report = {}
    for label, adapter in (("base", None), ("lora", args.adapter)):
        backend = LocalBackend(args.model, adapter, args.device,
                               args.max_new_tokens, args.repetition_penalty)
        report[label], records = evaluate(backend, rows)
        out = args.adapter / f"{args.name}_{label}_predictions.jsonl"
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        del backend
    (args.adapter / f"{args.name}_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
