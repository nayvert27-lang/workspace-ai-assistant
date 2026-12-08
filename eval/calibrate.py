"""Подбор порога релевантности на калибровочном наборе, отдельном от эталонных вопросов.

    python -m eval.calibrate
"""

import asyncio
from pathlib import Path

from eval.common import load_retriever
from eval.retrieval import best_threshold, gate_metrics, read_jsonl, top_scores


async def main() -> None:
    retriever, _ = await load_retriever()
    scores = await top_scores(retriever, read_jsonl(Path("eval/datasets/rag_calibration.jsonl")))
    threshold = best_threshold(scores)
    print(f"RELEVANCE_THRESHOLD={threshold:.2f}")
    print(gate_metrics(scores, threshold))
    await retriever.store.close()


if __name__ == "__main__":
    asyncio.run(main())
