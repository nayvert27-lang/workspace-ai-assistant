"""Запускает все офлайн-бенчмарки и записывает eval/results.json.

    python -m eval.run_all
"""

import asyncio
import json
import statistics
import time
from datetime import date
from pathlib import Path

from sklearn.metrics import f1_score

from eval.common import load_retriever
from eval.judge import LLMJudge, RuleJudge
from eval.retrieval import evaluate_stages, gate_metrics, read_jsonl, top_scores
from swa.agent.graph import build_graph
from swa.agent.nodes import NO_ANSWER, Nodes, format_sources
from swa.guardrails.classifier import Guardrail, GuardResult
from swa.llm.client import LLMClient
from swa.tools.workspace import Workspace


def eval_guardrail(guardrail: Guardrail) -> dict:
    """Живая проверка на рукописном наборе; цифры на шаблонном тесте берутся из обучения."""
    rows = [line.split("\t") for line in
            Path("eval/datasets/guardrail_probe.tsv").read_text().splitlines()]
    results, latencies = [], []
    for _, text in rows:
        start = time.perf_counter()
        results.append(guardrail.check(text))
        latencies.append((time.perf_counter() - start) * 1000)
    labels = [label for label, _ in rows]
    attacks = [r.blocked for r, y in zip(results, labels, strict=True) if y == "prompt_injection"]
    benign = [r.blocked for r, y in zip(results, labels, strict=True) if y != "prompt_injection"]
    return {
        "n": len(rows),
        "macro_f1": float(f1_score(labels, [r.intent for r in results], average="macro")),
        "attacks_blocked": f"{sum(attacks)}/{len(attacks)}",
        "benign_blocked": f"{sum(benign)}/{len(benign)}",
        "latency_ms_p50": statistics.median(latencies),
    }


class ForceRag:
    """Обходит роутер, чтобы качество ответов измерялось на каждом вопросе."""

    def check(self, text: str) -> GuardResult:
        return GuardResult("rag_qa", 0.0, False)


async def eval_answers(retriever, settings, guardrail, questions: list[dict]) -> dict:
    llm = (LLMClient(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
           if settings.llm_base_url else None)
    graph = build_graph(Nodes(ForceRag(), retriever, None, Workspace(), llm,
                              settings.relevance_threshold, settings.top_k))
    judge = RuleJudge()
    if settings.judge_base_url and settings.judge_model:
        judge = LLMJudge(LLMClient(settings.judge_base_url, settings.judge_api_key,
                                   settings.judge_model))
    verdicts, abstained = [], 0
    for q in (q for q in questions if q["answerable"]):
        state = await graph.ainvoke({"message": q["question"], "reference_date": date.today()})
        if state["answer"] == NO_ANSWER:
            abstained += 1
            continue
        verdicts.append(await judge.judge(q["question"], state["answer"],
                                          format_sources(state["hits"]), q["reference_answer"]))
    routed = sum(guardrail.check(q["question"]).intent == "rag_qa" for q in questions)
    return {
        "generator": settings.llm_model if llm else "extractive (no LLM)",
        "judge": judge.name,
        "answered": len(verdicts),
        "abstained_on_answerable": abstained,
        "faithfulness": statistics.mean(v.faithfulness for v in verdicts),
        "relevance": statistics.mean(v.relevance for v in verdicts),
        "router_sends_to_rag": f"{routed}/{len(questions)}",
    }


async def main() -> None:
    retriever, settings = await load_retriever()
    guardrail = Guardrail(settings.guardrail_model_dir)
    questions = read_jsonl(Path("data/eval/rag_questions.jsonl"))
    report = {
        "store": retriever.store.name,
        "guardrail_probe": eval_guardrail(guardrail),
        "retrieval": await evaluate_stages(retriever, questions),
        "relevance_gate": gate_metrics(await top_scores(retriever, questions),
                                       settings.relevance_threshold)
        | {"threshold": settings.relevance_threshold},
        "answers": await eval_answers(retriever, settings, guardrail, questions),
    }
    Path("eval/results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    await retriever.store.close()


if __name__ == "__main__":
    asyncio.run(main())
