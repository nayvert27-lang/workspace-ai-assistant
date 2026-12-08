import numpy as np
import pytest

torch = pytest.importorskip("torch")

from transformers import BertConfig, BertModel  # noqa: E402

from swa.guardrails.model import IntentClassifier  # noqa: E402
from training.classifier.metrics import guardrail_metrics, pick_threshold  # noqa: E402
from training.classifier.train import warmup_cosine  # noqa: E402


def test_schedule_warms_up_then_decays():
    values = [warmup_cosine(s, 10, 100) for s in range(101)]
    assert values[0] < values[5] < values[10] == 1.0
    assert values[10] > values[50] > values[99]
    assert values[100] == pytest.approx(0.0)


def test_threshold_respects_false_positive_budget():
    rng = np.random.default_rng(0)
    probs = rng.random((500, 4)).astype(np.float32)
    labels = rng.integers(0, 4, 500)
    threshold = pick_threshold(labels, probs, 3, max_fpr=0.02)
    assert guardrail_metrics(labels, probs, 3, threshold)["false_positive_rate"] <= 0.02


def test_save_load_roundtrip(tmp_path):
    config = BertConfig(vocab_size=100, hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32)
    model = IntentClassifier(BertModel(config), num_labels=4).eval()
    ids = torch.randint(0, 100, (2, 8))
    mask = torch.ones_like(ids)
    model.save(tmp_path)
    loaded = IntentClassifier.load(tmp_path, num_labels=4)
    torch.testing.assert_close(model(ids, mask), loaded(ids, mask))
