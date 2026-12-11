import json
import shutil
from pathlib import Path
import pandas as pd

from src.evaluation.metrics import ModelPrediction, evaluate_predictions
from src.verification.pytest_synthesizer import DifferentialPytestGate

DATASET_PATH = "data/benchmark_dataset.jsonl"
ZS_PATH = "data/zero_shot_predictions.json"
DRIVE_DIR = Path("/content/drive/MyDrive/graph-risk-engine-data")


def restore_from_drive() -> None:
    Path("data").mkdir(parents=True, exist_ok=True)
    if DRIVE_DIR.exists():
        for fname in ("benchmark_dataset.jsonl", "zero_shot_predictions.json", "differential_witness_verdicts.json"):
            src = DRIVE_DIR / fname
            dst = Path("data") / fname
            if not dst.exists() and src.exists():
                shutil.copy2(src, dst)
                print(f"Drive'dan kopyalandı: {fname}")


def main() -> None:
    restore_from_drive()
    rows = [json.loads(line) for line in Path(DATASET_PATH).read_text(encoding="utf-8").splitlines() if line.strip()]
    raw_zs = json.loads(Path(ZS_PATH).read_text(encoding="utf-8"))

    preds_diff = {
        sid: ModelPrediction(
            sample_id=sid,
            risk_prob=float(pair["diff_only"]["risk_prob"]),
            suspected_nodes=pair["diff_only"].get("suspected_nodes", []),
            failure_hypothesis=pair["diff_only"].get("failure_hypothesis", ""),
        )
        for sid, pair in raw_zs.items()
    }

    preds_graph = {
        sid: ModelPrediction(
            sid,
            float(pair["graph_llm"]["risk_prob"]),
            pair["graph_llm"].get("suspected_nodes", []),
            pair["graph_llm"].get("failure_hypothesis", ""),
        )
        for sid, pair in raw_zs.items()
    }

    gate = DifferentialPytestGate(model_id="Qwen/Qwen3-8B", tau_low=0.50, attenuation=0.25)
    preds_verified, verdicts = gate.verify_dataset(rows, preds_graph)

    results = [
        {"Model": "1. Qwen3-8B (Diff-Only)", **evaluate_predictions(DATASET_PATH, preds_diff, threshold=0.50)},
        {"Model": "2. Qwen3-8B + L4 Blast-Radius Graph", **evaluate_predictions(DATASET_PATH, preds_graph, threshold=0.50)},
        {"Model": "3. Qwen3-8B + L4 Graph + Differential Pytest Gate", **evaluate_predictions(DATASET_PATH, preds_verified, threshold=0.50)},
    ]

    print("\n=== KATMAN 4 DİFERANSİYEL PYTEST ABLASYON TABLOSU ===")
    print(pd.DataFrame(results).to_string(index=False))

    vdf = pd.DataFrame([
        {"label": next(r["label"] for r in rows if r["sample_id"] == v.sample_id), "status": v.status}
        for v in verdicts
    ])
    print("\nKarar Dağılımı (Gerçek Etiketlere Göre):")
    print(pd.crosstab(vdf["label"], vdf["status"]))

    verified_list = [v for v in verdicts if v.status == "VERIFIED_WITNESS"]
    print(f"\nBulunan Gerçek Pytest Kanıtı (Witness) Sayısı: {len(verified_list)}")
    for v in verified_list[:2]:
        print(f"\n--- ÖRNEK KANIT: {v.sample_id} ---")
        print(v.generated_test)
        print("Log:", v.execution_log)


if __name__ == "__main__":
    main()
