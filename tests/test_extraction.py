import json
from datetime import date

import httpx
import pytest
from openai import AsyncOpenAI

from swa.extraction.extractor import Extractor, OpenAIBackend
from swa.extraction.parsing import ExtractionError, parse_lenient, parse_strict
from training.lora.metrics import exact_match, field_f1

EVENT = {"type": "calendar_event", "title": "Demo", "date": "2026-03-02",
         "start_time": "10:00", "location": None, "attendees": ["Anna", "Sam"]}
REF = date(2026, 3, 1)


class Stub:
    def __init__(self, name, output):
        self.name, self.output = name, output

    def generate(self, messages):
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


def test_fenced_output_is_lenient_only():
    raw = f"Sure!\n```json\n{json.dumps(EVENT)}\n```"
    assert parse_lenient(raw).title == "Demo"
    with pytest.raises(ExtractionError):
        parse_strict(raw)


def test_metrics_ignore_order_and_penalise_invalid():
    gold = parse_strict(json.dumps(EVENT))
    reordered = parse_strict(json.dumps({**EVENT, "attendees": ["sam", "anna"]}))
    assert exact_match(reordered, gold)
    assert field_f1([(gold, gold), (None, gold)])["overall"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("bad", [RuntimeError("down"), "not json", '{"type":"calendar_event"}'])
async def test_falls_back_on_failure_or_invalid_output(bad):
    extractor = Extractor([Stub("primary", bad), Stub("backup", '{"type":"none"}')])
    assert (await extractor.extract("hi", REF)).backend == "backup"


async def test_raises_when_every_backend_fails():
    with pytest.raises(ExtractionError):
        await Extractor([Stub("only", "nope")]).extract("hi", REF)


async def test_openai_compatible_backend():
    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(EVENT)}}],
        })

    client = AsyncOpenAI(
        base_url="http://llm.test/v1", api_key="test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    backend = OpenAIBackend("unused", "unused", "m", client=client)
    result = await Extractor([backend]).extract("Demo tomorrow at 10", REF)
    assert result.extraction.title == "Demo"
