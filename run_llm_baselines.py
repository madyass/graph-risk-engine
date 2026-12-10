import json
from pathlib import Path
import pandas as pd

from src.data_factory.build_dataset import build_benchmark_dataset
from src.evaluation.llm_eval import QwenRiskEvaluator
from src.evaluation.metrics import ModelPrediction, evaluate_predictions

DATASET_PATH = "data/benchmark_dataset.jsonl"

if not Path(DATASET_PATH).exists():
    repos = ["psf/requests", "pallets/flask", "pytest-dev/pytest", "scikit-learn/scikit-learn"]
    build_benchmark_dataset(repos, buggy_per_repo=8, clean_per_repo=8, output_path=DATASET_PATH)

rows = [json.loads(line) for line in Path(DATASET_PATH).read_text(encoding="utf-8").splitlines() if line.strip()]
print(f"Toplam değerlendirilecek örnek sayısı: {len(rows)}")

# 1. Deterministik Graf Baseline
b_static: dict[str, ModelPrediction] = {
    r["sample_id"]: ModelPrediction(
        sample_id=r["sample_id"],
        risk_prob=float(r["structural_metrics"].get("static_risk_score", 0.0)),
        suspected_nodes=[],
    )
    for r in rows
}

# 2. Qwen3-8B Zero-Shot Kıyaslaması (Diff-Only vs L4 Graph-Context)
evaluator = QwenRiskEvaluator(model_id="Qwen/Qwen3-8B")
preds_diff_only = evaluator.predict_dataset(rows, use_graph=False)
preds_graph_llm = evaluator.predict_dataset(rows, use_graph=True)

results = [
    {"Model": "1. L4 Graph Static Risk (No LLM)", **evaluate_predictions(DATASET_PATH, b_static, threshold=0.45)},
    {"Model": "2. Qwen3-8B (Diff-Only)", **evaluate_predictions(DATASET_PATH, preds_diff_only, threshold=0.50)},
    {"Model": "3. Qwen3-8B + L4 Blast-Radius Graph", **evaluate_predictions(DATASET_PATH, preds_graph_llm, threshold=0.50)},
]

df = pd.DataFrame(results)
print("\n=== ZERO-SHOT ABLATION TABLOSU: GRAF BAĞLAMININ ETKİSİ ===")
print(df.to_string(index=False))

# Tahminleri kaydet (hata analizi ve Katman 4 kanıt kapısı için)
out_preds = {
    sid: {
        "diff_only": preds_diff_only[sid].__dict__,
        "graph_llm": preds_graph_llm[sid].__dict__,
    }
    for sid in preds_graph_llm
}
Path("data/zero_shot_predictions.json").write_text(json.dumps(out_preds, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nDetaylı tahminler 'data/zero_shot_predictions.json' dosyasına kaydedildi.")
