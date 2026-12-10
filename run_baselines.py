import json
from pathlib import Path
import pandas as pd

from src.data_factory.build_dataset import build_benchmark_dataset
from src.evaluation.metrics import ModelPrediction, evaluate_predictions

DATASET_PATH = "data/benchmark_dataset.jsonl"

if not Path(DATASET_PATH).exists():
    repos = ["psf/requests", "pallets/flask", "pytest-dev/pytest", "scikit-learn/scikit-learn"]
    build_benchmark_dataset(repos, buggy_per_repo=8, clean_per_repo=8, output_path=DATASET_PATH)

rows = [json.loads(line) for line in Path(DATASET_PATH).read_text(encoding="utf-8").splitlines() if line.strip()]

# Baseline 1: Sadece Diff Boyutu (Klasik Churn Proxy)
b1_preds: dict[str, ModelPrediction] = {}
# Baseline 2: Bizim L4 Graph-to-Tree Deterministik Yapısal Risk Skoru (AI Yok)
b2_preds: dict[str, ModelPrediction] = {}

for r in rows:
    sid = r["sample_id"]
    m = r["structural_metrics"]

    # B1: Sadece değişen satır/karakter uzunluğuna bakan yüzeysel proxy
    diff_prob = min(0.95, max(0.05, len(r["diff_text"]) / 3500.0))
    b1_preds[sid] = ModelPrediction(sample_id=sid, risk_prob=diff_prob, suspected_nodes=[])

    # B2: L4 Çok Katmanlı Graf Structural Risk Skoru
    struct_prob = float(m.get("static_risk_score", 0.0))
    b2_preds[sid] = ModelPrediction(sample_id=sid, risk_prob=struct_prob, suspected_nodes=[])

summary = [
    {"Model": "Baseline 1: Diff-Size Heuristic", **evaluate_predictions(DATASET_PATH, b1_preds, threshold=0.45)},
    {"Model": "Baseline 2: L4 Graph Structural Risk", **evaluate_predictions(DATASET_PATH, b2_preds, threshold=0.45)},
]

print("\n=== VERİ FABRİKASI & DETERMINİSTİK BASELINE SONUÇLARI ===")
print(pd.DataFrame(summary).to_string(index=False))
