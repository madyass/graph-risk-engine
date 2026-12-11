from __future__ import annotations

import ast
import gc
import json
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.evaluation.metrics import ModelPrediction

WITNESS_SYSTEM_PROMPT = """You are an expert Python test engineer writing a minimal, self-contained pytest unit test to verify a suspected regression in a Pull Request.
You will be given:
1. The BEFORE (parent) code snippet and AFTER (PR) code snippet.
2. A failure hypothesis describing the suspected bug.

Write a single self-contained Python test file that:
- Defines any minimal stubs/mocks needed if external objects are referenced, so it runs standalone without network or missing imports.
- Calls the target function/logic under the exact edge-case inputs described in the hypothesis.
- PASSES on the BEFORE code and FAILS (raises AssertionError or an unhandled exception) on the AFTER code if the bug is real.

Respond ONLY with a valid ```python ... ``` code block containing `def test_witness():`."""


@dataclass
class DifferentialTestVerdict:
    sample_id: str
    status: str  # "LOW_RISK_BYPASS" | "VERIFIED_WITNESS" | "UNVERIFIED_CLEAN_PASS" | "INVALID_TEST_FILTERED"
    original_prob: float
    calibrated_prob: float
    generated_test: str
    execution_log: str


def reconstruct_before_after_from_diff(diff_text: str) -> tuple[str, str]:
    before_lines: list[str] = []
    after_lines: list[str] = []

    for line in diff_text.splitlines():
        if line.startswith(("diff --git", "index ", "--- ", "+++ ", "@@")):
            continue
        if line.startswith("-"):
            before_lines.append(line[1:])
        elif line.startswith("+"):
            after_lines.append(line[1:])
        else:
            content = line[1:] if line.startswith(" ") else line
            before_lines.append(content)
            after_lines.append(content)

    return textwrap.dedent("\n".join(before_lines)), textwrap.dedent("\n".join(after_lines))


def clean_and_repair_test(raw_output: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL).strip()
    match = re.search(r"```(?:python)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    code = match.group(1).strip() if match else cleaned
    code = re.sub(r"^```(?:python)?\s*", "", code)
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


def extract_test_body_only(test_code: str) -> str:
    tree = ast.parse(test_code)
    lines = test_code.splitlines()
    test_funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    if not test_funcs:
        return test_code
    fn = test_funcs[0]
    return "\n".join(lines[fn.lineno - 1 : fn.end_lineno])


class DifferentialPytestGate:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-8B",
        tau_low: float = 0.50,
        attenuation: float = 0.25,
    ) -> None:
        self.tau_low = tau_low
        self.attenuation = attenuation
        print(f"Witness Sentezleyici Model Yükleniyor (4-bit): {model_id}...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
        )
        self.model.eval()

    @torch.inference_mode()
    def synthesize_test(self, before_code: str, after_code: str, hypothesis: str, graph_ctx: str) -> str:
        user_prompt = (
            f"### FAILURE HYPOTHESIS\n{hypothesis}\n\n"
            f"### GRAPH CONTEXT SUMMARY\n{graph_ctx[:1200]}\n\n"
            f"### BEFORE (PARENT S_{{t-1}})\n```python\n{before_code[:1400]}\n```\n\n"
            f"### AFTER (PR S_t)\n```python\n{after_code[:1400]}\n```\n\n"
            "Write the standalone `def test_witness():` now."
        )
        messages = [
            {"role": "system", "content": WITNESS_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        inputs = self.tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=2800).to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=380,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        del inputs, outputs, gen_ids
        gc.collect()
        torch.cuda.empty_cache()

        return clean_and_repair_test(raw_text)

    def _run_pytest_snippet(self, code_str: str) -> tuple[bool, str]:
        try:
            ast.parse(code_str)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"

        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test_witness_case.py"
            test_file.write_text(code_str, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", "--tb=short", str(test_file)],
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                out = (proc.stdout + "\n" + proc.stderr).strip()
                return (proc.returncode == 0), out[-300:]
            except subprocess.TimeoutExpired:
                return False, "TimeoutExpired (>5s)"
            except Exception as exc:
                return False, f"ExecError: {exc}"

    def _evaluate_candidate(self, before_code: str, after_code: str, repaired_test: str) -> tuple[str, str]:
        if not repaired_test or "def test_" not in repaired_test:
            return "INVALID_TEST_FILTERED", "No valid test_ function generated"

        test_fn_only = extract_test_body_only(repaired_test)
        header = (
            "import pytest\n"
            "from typing import Any, Optional, List, Dict, Tuple, Union\n"
            "from unittest.mock import Mock, MagicMock\n\n"
        )
        before_script = f"{header}{before_code}\n\n{test_fn_only}\n"
        after_script = f"{header}{after_code}\n\n{test_fn_only}\n"

        # 1. Doğrudan BEFORE vs AFTER diferansiyel yürütme
        before_ok, log_b = self._run_pytest_snippet(before_script)
        if before_ok:
            after_ok, log_a = self._run_pytest_snippet(after_script)
            if not after_ok:
                last_a = log_a.splitlines()[-1] if log_a else ""
                return "VERIFIED_WITNESS", f"Diff-AST: PASSED on S_{{t-1}}, FAILED on S_t ({last_a})"
            return "UNVERIFIED_CLEAN_PASS", "Diff-AST: Passed on both S_{t-1} and S_t"

        # 2. Diff parçası eksik bağlamdan dolayı çalışmadıysa modelin kendi self-contained testini dene
        sc_ok, log_sc = self._run_pytest_snippet(repaired_test)
        if sc_ok:
            return "UNVERIFIED_CLEAN_PASS", "Self-contained test passed without triggering regression"

        last_b = log_b.splitlines()[-1] if log_b else ""
        return "INVALID_TEST_FILTERED", f"Unresolved context on parent: {last_b}"

    def verify_dataset(
        self,
        samples: list[dict[str, Any]],
        preds: dict[str, ModelPrediction],
        cache_path: str = "data/differential_witness_verdicts.json",
        drive_backup_dir: str = "/content/drive/MyDrive/graph-risk-engine-data",
    ) -> tuple[dict[str, ModelPrediction], list[DifferentialTestVerdict]]:
        updated_preds: dict[str, ModelPrediction] = {}
        verdicts: list[DifferentialTestVerdict] = []
        cache_file = Path(cache_path)
        drive_dir = Path(drive_backup_dir)
        cached: dict[str, dict[str, Any]] = {}

        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))

        high_risk_total = sum(1 for s in samples if preds[s["sample_id"]].risk_prob >= self.tau_low)
        processed_hr = 0

        for sample in samples:
            sid = sample["sample_id"]
            pred = preds[sid]

            if pred.risk_prob < self.tau_low:
                v = DifferentialTestVerdict(
                    sample_id=sid,
                    status="LOW_RISK_BYPASS",
                    original_prob=pred.risk_prob,
                    calibrated_prob=pred.risk_prob,
                    generated_test="",
                    execution_log="Below tau_low",
                )
                updated_preds[sid] = pred
                verdicts.append(v)
                continue

            processed_hr += 1
            before_code, after_code = reconstruct_before_after_from_diff(sample.get("diff_text", ""))

            if sid in cached and cached[sid].get("generated_test"):
                repaired_test = clean_and_repair_test(cached[sid]["generated_test"])
            else:
                repaired_test = self.synthesize_test(
                    before_code=before_code,
                    after_code=after_code,
                    hypothesis=pred.failure_hypothesis,
                    graph_ctx=sample.get("graph_tree_context", ""),
                )

            status, ev = self._evaluate_candidate(before_code, after_code, repaired_test)

            if status == "VERIFIED_WITNESS":
                cal_prob = min(0.98, max(pred.risk_prob, 0.90))
            else:
                cal_prob = round(pred.risk_prob * self.attenuation, 4)

            v = DifferentialTestVerdict(
                sample_id=sid,
                status=status,
                original_prob=pred.risk_prob,
                calibrated_prob=cal_prob,
                generated_test=repaired_test,
                execution_log=ev,
            )

            cached[sid] = v.__dict__
            cache_file.write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")
            if drive_dir.exists():
                shutil.copy2(cache_file, drive_dir / cache_file.name)

            updated_preds[sid] = ModelPrediction(
                sample_id=sid,
                risk_prob=v.calibrated_prob,
                suspected_nodes=pred.suspected_nodes,
                failure_hypothesis=f"[{v.status}] {pred.failure_hypothesis}",
            )
            verdicts.append(v)

            if processed_hr % 5 == 0 or processed_hr == high_risk_total:
                print(f"[Differential Pytest Gate] {processed_hr}/{high_risk_total} yüksek riskli PR test edildi...")

        return updated_preds, verdicts
