from __future__ import annotations

import ast
import gc
import json
import re
import subprocess
import sys
import tempfile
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
    """
    Unified diff içinden bağlam satırları + (-) satırlarıyla BEFORE kodunu,
    bağlam satırları + (+) satırlarıyla AFTER kodunu yeniden inşa eder.
    """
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

    return "\n".join(before_lines), "\n".join(after_lines)


def extract_python_block(raw_output: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL).strip()
    match = re.search(r"```(?:python)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    code = match.group(1).strip() if match else cleaned
    return code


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
            max_new_tokens=360,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        del inputs, outputs, gen_ids
        gc.collect()
        torch.cuda.empty_cache()

        return extract_python_block(raw_text)

    def _run_test_against_code(self, target_code: str, test_code: str) -> tuple[bool, str]:
        """
        Hedef kodu ve test kodunu izole bir geçici dizinde pytest ile çalıştırır.
        Dönüş: (test_passed, log_output)
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            combined = (
                "import pytest\n"
                "from typing import Any, Optional, List, Dict, Tuple, Union\n\n"
                "# --- TARGET REVISION CODE ---\n"
                f"{target_code}\n\n"
                "# --- SYNTHESIZED WITNESS TEST ---\n"
                f"{test_code}\n"
            )
            test_file = tmp_path / "test_witness_case.py"
            test_file.write_text(combined, encoding="utf-8")

            try:
                ast.parse(combined)
            except SyntaxError as exc:
                return False, f"SyntaxError: {exc}"

            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", "--tb=short", str(test_file)],
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                out = (proc.stdout + "\n" + proc.stderr).strip()
                return (proc.returncode == 0), out[-400:]
            except subprocess.TimeoutExpired:
                return False, "TimeoutExpired (>5s)"
            except Exception as exc:
                return False, f"ExecError: {exc}"

    def verify_dataset(
        self,
        samples: list[dict[str, Any]],
        preds: dict[str, ModelPrediction],
        cache_path: str = "data/differential_witness_verdicts.json",
    ) -> tuple[dict[str, ModelPrediction], list[DifferentialTestVerdict]]:
        updated_preds: dict[str, ModelPrediction] = {}
        verdicts: list[DifferentialTestVerdict] = []
        cache_file = Path(cache_path)
        cached: dict[str, dict[str, Any]] = {}

        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            print(f"Önbellekten {len(cached)} diferansiyel test sonucu yüklendi.")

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
            if sid in cached:
                v = DifferentialTestVerdict(**cached[sid])
            else:
                before_code, after_code = reconstruct_before_after_from_diff(sample.get("diff_text", ""))
                test_code = self.synthesize_test(
                    before_code=before_code,
                    after_code=after_code,
                    hypothesis=pred.failure_hypothesis,
                    graph_ctx=sample.get("graph_tree_context", ""),
                )

                before_ok, log_before = self._run_test_against_code(before_code, test_code)
                if not before_ok:
                    # Ebeveyn sürümde bile geçmeyen test geçersiz/halüsinasyonlu kabul edilir
                    new_p = round(pred.risk_prob * self.attenuation, 4)
                    v = DifferentialTestVerdict(
                        sample_id=sid,
                        status="INVALID_TEST_FILTERED",
                        original_prob=pred.risk_prob,
                        calibrated_prob=new_p,
                        generated_test=test_code,
                        execution_log=f"Failed on parent S_{{t-1}}: {log_before}",
                    )
                else:
                    after_ok, log_after = self._run_test_against_code(after_code, test_code)
                    if not after_ok:
                        # Parent S_{t-1}'de GEÇTİ, PR S_t'de PATLADI -> KESİN KANIT!
                        boosted = min(0.98, max(pred.risk_prob, 0.90))
                        v = DifferentialTestVerdict(
                            sample_id=sid,
                            status="VERIFIED_WITNESS",
                            original_prob=pred.risk_prob,
                            calibrated_prob=boosted,
                            generated_test=test_code,
                            execution_log=f"PASSED on S_{{t-1}}, FAILED on S_t: {log_after}",
                        )
                    else:
                        # İki sürümde de geçti -> Regresyon kanıtlanamadı, yanlış alarm bastırılır
                        new_p = round(pred.risk_prob * self.attenuation, 4)
                        v = DifferentialTestVerdict(
                            sample_id=sid,
                            status="UNVERIFIED_CLEAN_PASS",
                            original_prob=pred.risk_prob,
                            calibrated_prob=new_p,
                            generated_test=test_code,
                            execution_log="Passed on both S_{t-1} and S_t",
                        )

                cached[sid] = v.__dict__
                cache_file.write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")

            prefix = "[VERIFIED-PYTEST]" if v.status == "VERIFIED_WITNESS" else f"[{v.status}]"
            updated_preds[sid] = ModelPrediction(
                sample_id=sid,
                risk_prob=v.calibrated_prob,
                suspected_nodes=pred.suspected_nodes,
                failure_hypothesis=f"{prefix} {pred.failure_hypothesis}",
            )
            verdicts.append(v)

            if processed_hr % 5 == 0 or processed_hr == high_risk_total:
                print(f"[Differential Pytest Gate] {processed_hr}/{high_risk_total} yüksek riskli PR test edildi...")

        return updated_preds, verdicts
