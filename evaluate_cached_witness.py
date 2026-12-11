import ast
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import pandas as pd

from src.evaluation.metrics import ModelPrediction, evaluate_predictions

DATASET_PATH = "data/benchmark_dataset.jsonl"
ZS_PATH = "data/zero_shot_predictions.json"
CACHE_PATH = "data/differential_witness_verdicts.json"
DRIVE_DIR = Path("/content/drive/MyDrive/graph-risk-engine-data")


def restore_from_drive() -> None:
    Path("data").mkdir(parents=True, exist_ok=True)
    if DRIVE_DIR.exists():
        for fname in ("benchmark_dataset.jsonl", "zero_shot_predictions.json", "differential_witness_verdicts.json"):
            src = DRIVE_DIR / fname
            dst = Path("data") / fname
            if not dst.exists() and src.exists():
                shutil.copy2(src, dst)


def run_isolated_test(test_code: str) -> tuple[str, str]:
    if not test_code or "def test_" not in test_code:
        return "INVALID_TEST_FILTERED", "No test function"
    try:
        ast.parse(test_code)
    except SyntaxError as exc:
        return "INVALID_TEST_FILTERED", f"SyntaxError: {exc}"

    with tempfile.TemporaryDirectory() as tmpdir:
        tf = Path(tmpdir) / "test_witness_case.py"
        tf.write_text(test_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", str(tf)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except Exception as exc:
            return "INVALID_TEST_FILTERED", f"Timeout/ExecError: {exc}"

    out = (proc.stdout + "\n" + proc.stderr).strip()
    last_line = out.splitlines()[-1] if out else ""

    if proc.returncode == 0:
        return "UNVERIFIED_CLEAN_PASS", f"Test passed without failure ({last_line})"

    # Ortam/import/isim hatalarını gerçek assertion/mantık patlamalarından ayır
    env_errors = ("SyntaxError", "IndentationError", "NameError", "ImportError", "ModuleNotFoundError", "AttributeError")
    if any(err in out for err in env_errors):
        return "INVALID_TEST_FILTERED", f"Broken test context: {last_line}"

    # AssertionError, ValueError, TypeError, KeyError, ZeroDivisionError vb. yakalandı
    return "VERIFIED_WITNESS", f"Regression assertion/exception triggered: {last_line}"


def main() -> None:
    restore_from_drive()
    rows = [json.loads(line) for line in Path(DATASET_PATH).read_text(encoding="utf-8").splitlines() if line.strip()]
    raw_zs = json.loads(Path(ZS_PATH).read_text(encoding="utf-8"))
    cached = json.loads(Path(CACHE_PATH).read_text(encoding="utf-8"))

    preds_diff = {
        sid: ModelPrediction(sid, float(p["diff_only"]["risk_prob"]), p["diff_only"].get("suspected_nodes", []), p["diff_only"].get("failure_hypothesis", ""))
        for sid, p in raw_zs.items()
    }
    preds_graph = {
        sid: ModelPrediction(sid, float(p["graph_llm"]["risk_prob"]), p["graph_llm"].get("suspected_nodes", []), p["graph_llm"].get("failure_hypothesis", ""))
        for sid, p in raw_zs.items()
    }

    preds_gate = {}
    verdict_rows = []
    attenuation = 0.30

    for sample in rows:
        sid = sample["sample_id"]
        base_p = preds_graph[sid]
        if base_p.risk_prob < 0.50:
            preds_gate[sid] = base_p
            verdict_rows.append({"sample_id": sid, "label": sample["label"], "status": "LOW_RISK_BYPASS", "log": ""})
            continue

        status, log = run_isolated_test(cached.get(sid, {}).get("generated_test", ""))
        if status == "VERIFIED_WITNESS":
            new_prob = min(0.98, max(base_p.risk_prob, 0.88))
        elif status == "UNVERIFIED_CLEAN_PASS":
            new_prob = round(base_p.risk_prob * 0.20, 4)
        else:
            # Test bozuksa olasılığı tamamen sıfırlamak yerine hafif sönümle
            new_prob = round(base_p.risk_prob * attenuation, 4)

        preds_gate[sid] = ModelPrediction(sid, new_prob, base_p.suspected_nodes, f"[{status}] {base_p.failure_hypothesis}")
        verdict_rows.append({"sample_id": sid, "label": sample["label"], "status": status, "log": log})

    results = [
        {"Model": "1. Qwen3-8B (Diff-Only)", **evaluate_predictions(DATASET_PATH, preds_diff, threshold=0.50)},
        {"Model": "2. Qwen3-8B + L4 Blast-Radius Graph", **evaluate_predictions(DATASET_PATH, preds_graph, threshold=0.50)},
        {"Model": "3. Qwen3-8B + L4 Graph + Pytest Witness Gate", **evaluate_predictions(DATASET_PATH, preds_gate, threshold=0.50)},
    ]

    print("\n=== KATMAN 4 PYTEST WITNESS ABLASYON TABLOSU (ÖNBELLEK ANALİZİ) ===")
    print(pd.DataFrame(results).to_string(index=False))

    vdf = pd.DataFrame(verdict_rows)
    print("\nKarar Dağılımı (Gerçek Etiketlere Göre):")
    print(pd.crosstab(vdf["label"], vdf["status"]))


if __name__ == "__main__":
    main()
