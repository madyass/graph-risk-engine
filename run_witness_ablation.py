import json
from pathlib import Path
import pandas as pd

from src.evaluation.metrics import ModelPrediction, evaluate_predictions
from src.verification.witness_gate import NeuroSymbolicWitnessGate

DATASET_PATH = "data/benchmark_dataset.jsonl"
GRAPH_PREDS_PATH = "data/cache_graph_llm.json"
DIFF_PREDS_PATH = "data/cache_diff_only.json"

rows = [json.loads(line) for line in Path(DATASET_PATH).read_text(encoding="utf-8").splitlines() if line.strip()]
raw_diff = json.loads(Path(DIFF_PREDS_PATH).read_text(encoding="utf-8"))
raw_graph = json.loads(Path(GRAPH_PREDS_PATH).read_text(encoding="utf-8"))

preds_diff = {k: ModelPrediction(**v) for k, v in raw_diff.items()}
preds_graph = {k: ModelPrediction(**v) for k, v in raw_graph.items()}

gate = NeuroSymbolicWitnessGate(tau_low=0.50, attenuation_factor=0.35)
preds_verified: dict[str, ModelPrediction] = {}
verdicts = []

for sample in rows:
    sid = sample["sample_id"]
    new_pred, verdict = gate.verify_prediction(sample, preds_graph[sid])
    preds_verified[sid] = new_pred
    verdicts.append(verdict)

results = [
    {"Model": "1. Qwen3-8B (Diff-Only)", **evaluate_predictions(DATASET_PATH, preds_diff, threshold=0.50)},
    {"Model": "2. Qwen3-8B + L4 Blast-Radius Graph", **evaluate_predictions(DATASET_PATH, preds_graph, threshold=0.50)},
    {"Model": "3. Qwen3-8B + L4 Graph + Z3/Witness Gate", **evaluate_predictions(DATASET_PATH, preds_verified, threshold=0.50)},
]

df = pd.DataFrame(results)
print("\n=== KATMAN 4 ABLASYON TABLOSU: KANIT KAPISININ FPR VE KALİBRASYON ETKİSİ ===")
print(df.to_string(index=False))

status_counts = pd.Series([v.status for v in verdicts]).value_counts().to_dict()
print("\nKanıt Kapısı Karar Dağılımı:", status_counts)
