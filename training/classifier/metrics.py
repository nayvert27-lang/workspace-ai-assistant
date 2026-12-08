"""Метрики классификации и guardrail. Входы — массивы numpy формы (n,) / (n, classes)."""

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def classification_metrics(labels: np.ndarray, probs: np.ndarray, injection_id: int) -> dict:
    preds = probs.argmax(axis=1)
    classes = list(range(probs.shape[1]))
    return {
        "accuracy": float((preds == labels).mean()),
        "macro_f1": float(f1_score(labels, preds, labels=classes, average="macro")),
        "roc_auc_ovr": float(roc_auc_score(labels, probs, multi_class="ovr", labels=classes)),
        "injection_roc_auc": float(roc_auc_score(labels == injection_id, probs[:, injection_id])),
    }


def guardrail_metrics(
    labels: np.ndarray, probs: np.ndarray, injection_id: int, threshold: float
) -> dict:
    blocked = probs[:, injection_id] >= threshold
    attack = labels == injection_id
    return {
        "recall": float(blocked[attack].mean()),
        "false_positive_rate": float(blocked[~attack].mean()),
    }


def pick_threshold(
    labels: np.ndarray, probs: np.ndarray, injection_id: int, max_fpr: float
) -> float:
    """Наименьший порог (наибольший recall), блокирующий не более `max_fpr` безобидных сообщений."""
    benign = np.sort(probs[labels != injection_id, injection_id])[::-1]
    allowed = int(max_fpr * len(benign))
    if allowed >= len(benign):
        return 0.0
    # Чуть выше первой безобидной оценки, которая должна проходить.
    return float(np.nextafter(benign[allowed], np.inf, dtype=benign.dtype))
