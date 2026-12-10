from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelPrediction:
    sample_id: str
    risk_prob: float                # p in [0, 1]
    suspected_nodes: list[str]      # Tahmin edilen hatalı fonksiyon ID'leri
    failure_hypothesis: str = ""


def brier_score(y_true: list[int], y_prob: list[float]) -> float:
    return sum((p - y) ** 2 for y, p in zip(y_true, y_prob)) / max(1, len(y_true))


def roc_auc_score_manual(y_true: list[int], y_prob: list[float]) -> float:
    pos = [p for y, p in zip(y_true, y_prob) if y == 1]
    neg = [p for y, p in zip(y_true, y_prob) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def evaluate_predictions(
    dataset_path: str | Path,
    predictions: dict[str, ModelPrediction],
    threshold: float = 0.5,
) -> dict[str, Any]:
    rows = [json.loads(line) for line in Path(dataset_path).read_text(encoding="utf-8").splitlines() if line.strip()]

    y_true: list[int] = []
    y_prob: list[float] = []
    tp = fp = tn = fn = 0
    loc_hits_top1 = 0
    loc_hits_top3 = 0
    bug_count = 0

    for row in rows:
        sid = row["sample_id"]
        if sid not in predictions:
            continue
        pred = predictions[sid]
        label = int(row["label"])
        prob = max(0.0, min(1.0, float(pred.risk_prob)))

        y_true.append(label)
        y_prob.append(prob)

        pred_cls = 1 if prob >= threshold else 0
        if label == 1 and pred_cls == 1:
            tp += 1
        elif label == 0 and pred_cls == 1:
            fp += 1
        elif label == 0 and pred_cls == 0:
            tn += 1
        elif label == 1 and pred_cls == 0:
            fn += 1

        if label == 1:
            bug_count += 1
            gt_nodes = set(row["ground_truth_nodes"])
            if pred.suspected_nodes:
                if pred.suspected_nodes[0] in gt_nodes:
                    loc_hits_top1 += 1
                if set(pred.suspected_nodes[:3]) & gt_nodes:
                    loc_hits_top3 += 1

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    fpr = fp / max(1, fp + tn)

    return {
        "N": len(y_true),
        "ROC_AUC": round(roc_auc_score_manual(y_true, y_prob), 3),
        "Brier_Score (Lower=Better)": round(brier_score(y_true, y_prob), 4),
        "F1": round(f1, 3),
        "Recall (TPR)": round(recall, 3),
        "False_Positive_Rate (FPR)": round(fpr, 3),
        "Loc_Top1_Acc": round(loc_hits_top1 / max(1, bug_count), 3),
        "Loc_Top3_Acc": round(loc_hits_top3 / max(1, bug_count), 3),
    }
