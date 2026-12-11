import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
import pandas as pd

from src.evaluation.metrics import ModelPrediction, evaluate_predictions

DATASET_PATH = "data/benchmark_dataset.jsonl"
ZS_PATH = "data/zero_shot_predictions.json"
CACHE_PATH = "data/differential_witness_verdicts.json"
DRIVE_BACKUP_DIR = Path("/content/drive/MyDrive/graph-risk-engine-data")


def ensure_data_files() -> None:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    if DRIVE_BACKUP_DIR.exists():
        for fname in ("benchmark_dataset.jsonl", "zero_shot_predictions.json", "differential_witness_verdicts.json"):
            dst = data_dir / fname
            src = DRIVE_BACKUP_DIR / fname
            if not dst.exists() and src.exists():
                shutil.copy2(src, dst)


def clean_and_repair_test(raw_test: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_test, flags=re.DOTALL).strip()
    code = re.sub(r"^```(?:python)?\s*", "", cleaned)
    code = re.sub(r"```\s*$", "", code).strip()
    lines = code.splitlines()
    while lines:
        candidate = "\n".join(lines)
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            lines.pop()
    return ""


def extract_before_after_blocks(diff_text: str) -> tuple[str, str]:
    before_lines, after_lines = [], []
    for line in diff_text.splitlines():
        if line.startswith(("diff --git", "index ", "--- ", "+++ ", "@@")):
            continue
        if line.startswith("-"):
            before_lines.append(line[1:])
        elif line.startswith("+"):
            after_lines.append(line[1:])
        else:
            c = line[1:] if line.startswith(" ") else line
            before_lines.append(c)
            after_lines.append(c)
    return textwrap.dedent("\n".join(before_lines)), textwrap.dedent("\n".join(after_lines))


def extract_test_body_only(test_code: str) -> str:
    tree = ast.parse(test_code)
    lines = test_code.splitlines()
    test_funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    if not test_funcs:
        return test_code
    fn = test_funcs[0]
    return "\n".join(lines[fn.lineno - 1 : fn.end_lineno])


def run_pytest_snippet(code_str: str) -> tuple[bool, str]:
    try:
        ast.parse(code_str)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    with tempfile.TemporaryDirectory() as tmpdir:
        tf = Path(tmpdir) / "test_diff_witness.py"
        tf.write_text(code_str, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", str(tf)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=5,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            return (proc.returncode == 0), out[-250:]
        except Exception as exc:
            return False, str(exc)


def evaluate_differential_candidate(sample: dict, entry: dict) -> tuple[str, str]:
    repaired_test = clean_and_repair_test(entry.get("generated_test", ""))
    if not repaired_test or "def test_" not in repaired_test:
        return "INVALID_TEST_FILTERED", "No valid test function"

    before_code, after_code = extract_before_after_blocks(sample.get("diff_text", ""))
    test_fn_only = extract_test_body_only(repaired_test)

    header = (
        "import pytest\n"
        "from typing import Any, Optional, List, Dict, Tuple, Union\n"
        "from unittest.mock import Mock, MagicMock\n\n"
    )
    before_script = f"{header}{before_code}\n\n{test_fn_only}\n"
    after_script = f"{header}{after_code}\n\n{test_fn_only}\n"

    before_ok, log_b = run_pytest_snippet(before_script)
    if before_ok:
        after_ok, log_a = run_pytest_snippet(after_script)
        if not after_ok:
            last_line = log_a.splitlines()[-1] if log_a else ""
            return "VERIFIED_WITNESS", f"Diff-AST: PASSED on S_{{t-1}}, FAILED on S_t ({last_line})"
        return "UNVERIFIED_CLEAN_PASS", "Diff-AST: Passed on both S_{t-1} and S_t"

    sc_ok, log_sc = run_pytest_snippet(repaired_test)
    if (
        not sc_ok
        and ("AssertionError" in log_sc or "Error" in log_sc)
        and "SyntaxError" not in log_sc
        and "IndentationError" not in log_sc
    ):
        last_line = log_sc.splitlines()[-1] if log_sc else ""
        return "VERIFIED_WITNESS", f"Self-Contained Witness triggered error: {last_line}"
    if sc_ok:
        return "UNVERIFIED_CLEAN_PASS", "Self-Contained test passed without triggering regression"

    last_b = log_b.splitlines()[-1] if log_b else ""
    return "INVALID_TEST_FILTERED", f"Unresolved context: {last_b}"


def main() -> None:
    ensure_data_files()
    rows = [json.loads(line) for line in Path(DATASET_PATH).read_text(encoding="utf-8").splitlines() if line.strip()]
    raw_zs = json.loads(Path(ZS_PATH).read_text(encoding="utf-8"))
    cached = json.loads(Path(CACHE_PATH).read_text(encoding="utf-8"))

    preds_diff = {
        sid: ModelPrediction(
            sid,
            float(p["diff_only"]["risk_prob"]),
            p["diff_only"].get("suspected_nodes", []),
            p["diff_only"].get("failure_hypothesis", ""),
        )
        for sid, p in raw_zs.items()
    }
    preds_graph = {
        sid: ModelPrediction(
            sid,
            float(p["graph_llm"]["risk_prob"]),
            p["graph_llm"].get("suspected_nodes", []),
            p["graph_llm"].get("failure_hypothesis", ""),
        )
        for sid, p in raw_zs.items()
    }

    preds_diff_gate = {}
    verdict_rows = []
    attenuation = 0.25

    for sample in rows:
        sid = sample["sample_id"]
        base_p = preds_graph[sid]
        if base_p.risk_prob < 0.50:
            preds_diff_gate[sid] = base_p
            verdict_rows.append({"sample_id": sid, "label": sample["label"], "status": "LOW_RISK_BYPASS", "ev": ""})
            continue

        status, ev = evaluate_differential_candidate(sample, cached[sid])
        if status == "VERIFIED_WITNESS":
            new_prob = min(0.98, max(base_p.risk_prob, 0.90))
        else:
            new_prob = round(base_p.risk_prob * attenuation, 4)

        preds_diff_gate[sid] = ModelPrediction(sid, new_prob, base_p.suspected_nodes, f"[{status}] {base_p.failure_hypothesis}")
        verdict_rows.append({"sample_id": sid, "label": sample["label"], "status": status, "ev": ev})

    results = [
        {"Model": "1. Qwen3-8B (Diff-Only)", **evaluate_predictions(DATASET_PATH, preds_diff, threshold=0.50)},
        {"Model": "2. Qwen3-8B + L4 Blast-Radius Graph", **evaluate_predictions(DATASET_PATH, preds_graph, threshold=0.50)},
        {"Model": "3. Qwen3-8B + L4 Graph + Differential Pytest Gate", **evaluate_predictions(DATASET_PATH, preds_diff_gate, threshold=0.50)},
    ]

    print("\n=== GÜNCEL KATMAN 4 DİFERANSİYEL PYTEST ABLASYON TABLOSU ===")
    print(pd.DataFrame(results).to_string(index=False))

    vdf = pd.DataFrame(verdict_rows)
    print("\nKarar Dağılımı (Gerçek Etiketlere Göre):")
    print(pd.crosstab(vdf["label"], vdf["status"]))


if __name__ == "__main__":
    main()
