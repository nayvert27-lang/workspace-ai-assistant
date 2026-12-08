"""Recall@K и MRR на каждом этапе поиска, а также поведение фильтра релевантности
(принять или отклонить)."""

import json
from pathlib import Path

from swa.rag.retriever import HybridRetriever

KS = (1, 3, 5)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def ranking_metrics(ranked: list[list[str]], relevant: list[set[str]]) -> dict[str, float]:
    """`ranked` содержит идентификаторы `doc_id#section`, лучшие первыми; по списку на вопрос."""
    n = len(ranked)
    out = {
        f"recall@{k}": sum(
            len(set(r[:k]) & gold) / len(gold) for r, gold in zip(ranked, relevant, strict=True)
        ) / n
        for k in KS
    }
    out["mrr"] = sum(
        next((1 / i for i, x in enumerate(r, 1) if x in gold), 0.0)
        for r, gold in zip(ranked, relevant, strict=True)
    ) / n
    return out


def section_ids(keys: list[str]) -> list[str]:
    return list(dict.fromkeys(k.rsplit("#", 1)[0] for k in keys))


async def evaluate_stages(retriever: HybridRetriever, questions: list[dict]) -> dict:
    """Абляция на вопросах, на которые есть ответ."""
    rows = [q for q in questions if q["answerable"]]
    gold = [{f"{r['doc_id']}#{r['section']}" for r in q["relevant"]} for q in rows]
    stages: dict[str, list] = {"bm25": [], "dense": [], "hybrid_rrf": [], "hybrid_rerank": []}
    for q in rows:
        text = q["question"]
        stages["bm25"].append(section_ids(retriever.sparse(text)))
        stages["dense"].append(section_ids(await retriever.dense(text)))
        stages["hybrid_rrf"].append(section_ids(await retriever.fused(text)))
        hits = await retriever.search(text, top_k=max(KS))
        stages["hybrid_rerank"].append(section_ids([h.chunk.key for h in hits]))
    return {name: ranking_metrics(ranked, gold) for name, ranked in stages.items()}


async def top_scores(retriever: HybridRetriever, questions: list[dict]) -> list[tuple]:
    out = []
    for q in questions:
        hits = await retriever.search(q["question"], top_k=1)
        out.append((hits[0].score if hits else float("-inf"), q["answerable"]))
    return out


def gate_metrics(scores: list[tuple], threshold: float) -> dict:
    answerable = [s for s, a in scores if a]
    unanswerable = [s for s, a in scores if not a]
    return {
        "unanswerable_rejection_rate": sum(s < threshold for s in unanswerable) / len(unanswerable),
        "answerable_false_rejection_rate": sum(s < threshold for s in answerable) / len(answerable),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
    }


def best_threshold(scores: list[tuple]) -> float:
    """Максимизирует сбалансированную точность; кандидаты — середины между наблюдаемыми оценками."""
    values = sorted({s for s, _ in scores})
    candidates = [(a + b) / 2 for a, b in zip(values, values[1:], strict=False)]

    def balanced(t: float) -> float:
        m = gate_metrics(scores, t)
        return m["unanswerable_rejection_rate"] - m["answerable_false_rejection_rate"]

    return max(candidates, key=balanced)
