import json

import httpx
import pytest
from openai import AsyncOpenAI

from eval.judge import LLMJudge, RuleJudge
from eval.retrieval import best_threshold, gate_metrics, ranking_metrics
from swa.llm.client import LLMClient
from swa.rag.chunking import chunk_markdown
from swa.rag.fusion import reciprocal_rank_fusion
from swa.rag.retriever import build_retriever
from swa.rag.sparse import BM25Index
from tests.fakes import HashEmbedder, OverlapReranker

DOC = "# Travel (2025, superseded)\n\n## Hotels\nLimit is 120 EUR.\n\n## Food\nPer diem 45 EUR.\n"


def test_every_chunk_keeps_the_document_title():
    chunks = chunk_markdown("travel", DOC)
    assert [c.section for c in chunks] == ["Hotels", "Food"]
    assert all("superseded" in c.content for c in chunks)


def test_rrf_rewards_agreement():
    assert reciprocal_rank_fusion([["a", "b"], ["b", "c"]])[0] == "b"


def test_bm25_matches_russian_word_forms_and_ignores_unknown_words():
    index = BM25Index(["Отпуск сотрудников", "Пароли и доступ", "Командировки"])
    assert index.search("про отпуска", 3) == [0]
    assert index.search("zzz", 3) == []


@pytest.mark.parametrize("url", [None, "postgresql+asyncpg://x:y@127.0.0.1:1/none"])
async def test_falls_back_to_memory(url):
    retriever = await build_retriever(
        chunk_markdown("travel", DOC), HashEmbedder(), OverlapReranker(), url
    )
    assert retriever.store.name == "memory"
    assert (await retriever.search("hotels limit", 1))[0].chunk.section == "Hotels"


def test_ranking_and_gate_metrics():
    metrics = ranking_metrics([["x", "a"], ["b"]], [{"a"}, {"b"}])
    assert metrics["recall@1"] == 0.5
    assert metrics["mrr"] == 0.75
    scores = [(2.0, True), (1.0, True), (-3.0, False)]
    assert gate_metrics(scores, best_threshold(scores))["unanswerable_rejection_rate"] == 1.0


async def test_rule_judge():
    good = await RuleJudge().judge("q", "Limit is 120 EUR. [1]", "Limit is 120 EUR.", "120 EUR")
    bad = await RuleJudge().judge("q", "Bananas cost 7", "Limit is 120 EUR.", "120 EUR")
    assert good.faithfulness == good.relevance == 1.0
    assert bad.faithfulness == bad.relevance == 0.0


@pytest.mark.parametrize("score,expected", [(5, 1.0), (9, None)])
async def test_llm_judge_validates_scores(score, expected):
    content = json.dumps({"faithfulness": score, "relevance": score, "reason": "r"})

    def handler(request):
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
        })

    client = AsyncOpenAI(base_url="http://llm.test/v1", api_key="test",
                         http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    judge = LLMJudge(LLMClient("unused", "unused", "m", client=client))
    if expected is None:
        with pytest.raises(ValueError):
            await judge.judge("q", "a", "c", "r")
    else:
        assert (await judge.judge("q", "a", "c", "r")).faithfulness == expected
