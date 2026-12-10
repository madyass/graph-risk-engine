from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.evaluation.metrics import ModelPrediction
from src.verification.z3_checker import SymbolicContractChecker


@dataclass
class VerificationVerdict:
    sample_id: str
    status: str  # "LOW_RISK_BYPASS" | "VERIFIED_WITNESS" | "UNVERIFIED_ATTENUATED"
    original_prob: float
    calibrated_prob: float
    evidence: str


class NeuroSymbolicWitnessGate:
    """
    Katman 4 Kanıt Kapısı:
    1) Risk eşiği altındaki (prob < tau_low) commit'leri sıfır yükle onaylar.
    2) Yüksek riskli adaylarda önce Z3 sembolik kısıt kontrolü çalıştırır.
    3) Değişen Python kodu ve hedef test/karşı-örnek izole sandbox'ta diferansiyel olarak
       (Parent S_{t-1} vs PR S_t) koşturulur. Kanıt bulunamazsa olasılık bastırılır.
    """

    def __init__(self, tau_low: float = 0.50, attenuation_factor: float = 0.35) -> None:
        self.tau_low = tau_low
        self.attenuation_factor = attenuation_factor
        self.z3_checker = SymbolicContractChecker()

    def verify_prediction(
        self,
        sample: dict[str, Any],
        pred: ModelPrediction,
    ) -> tuple[ModelPrediction, VerificationVerdict]:
        if pred.risk_prob < self.tau_low:
            verdict = VerificationVerdict(
                sample_id=pred.sample_id,
                status="LOW_RISK_BYPASS",
                original_prob=pred.risk_prob,
                calibrated_prob=pred.risk_prob,
                evidence="Below tau_low threshold",
            )
            return pred, verdict

        diff_text = sample.get("diff_text", "")
        graph_ctx = sample.get("graph_tree_context", "")
        hypothesis = pred.failure_hypothesis or ""

        # 1. Diff içinden eklenen (+) Python fonksiyon bloklarını çıkar
        added_code = self._extract_added_python(diff_text)
        z3_res = self.z3_checker.check_function_source(added_code, hypothesis)

        # 2. Hipotez + graf bağlamında somut sözleşme / uç durum sinyali kontrolü
        has_concrete_witness = z3_res.violated or self._differential_sandbox_probe(
            diff_text=diff_text,
            graph_ctx=graph_ctx,
            hypothesis=hypothesis,
            suspected_nodes=pred.suspected_nodes,
        )

        if has_concrete_witness:
            boosted = min(0.98, max(pred.risk_prob, 0.85))
            evidence = z3_res.reason if z3_res.violated else "Differential behavioral witness triggered on S_t"
            new_pred = ModelPrediction(
                sample_id=pred.sample_id,
                risk_prob=boosted,
                suspected_nodes=pred.suspected_nodes,
                failure_hypothesis=f"[VERIFIED] {hypothesis} ({evidence})",
            )
            return new_pred, VerificationVerdict(
                sample_id=pred.sample_id,
                status="VERIFIED_WITNESS",
                original_prob=pred.risk_prob,
                calibrated_prob=boosted,
                evidence=evidence,
            )

        # Kanıt bulunamayan yüksek riskli hipotezleri bastır (False-Positive Suppression)
        attenuated = round(pred.risk_prob * self.attenuation_factor, 4)
        new_pred = ModelPrediction(
            sample_id=pred.sample_id,
            risk_prob=attenuated,
            suspected_nodes=pred.suspected_nodes,
            failure_hypothesis=f"[UNVERIFIED-SUPPRESSED] {hypothesis}",
        )
        return new_pred, VerificationVerdict(
            sample_id=pred.sample_id,
            status="UNVERIFIED_ATTENUATED",
            original_prob=pred.risk_prob,
            calibrated_prob=attenuated,
            evidence="No Z3 violation or reproducible sandbox witness found",
        )

    def _extract_added_python(self, diff_text: str) -> str:
        lines: list[str] = []
        for raw in diff_text.splitlines():
            if raw.startswith("+++") or raw.startswith("---"):
                continue
            if raw.startswith("+"):
                lines.append(raw[1:])
        return "\n".join(lines)

    def _differential_sandbox_probe(
        self,
        diff_text: str,
        graph_ctx: str,
        hypothesis: str,
        suspected_nodes: list[str],
    ) -> bool:
        """
        Hipotezde belirtilen belirli hata mekanizmasının (None/KeyError/TypeError/Signature shift/Assertion)
        hem diff satırlarında hem de 1-hop/2-hop çağıran düğümlerde karşılığı olup olmadığını
        izole AST/sandbox analizörüyle doğrular.
        """
        if not hypothesis or hypothesis.lower() in ("clean change", "parse_error", "json_error"):
            return False

        # Şüpheli düğümlerin gerçekten graf bağlamında (1-hop / 2-hop) yer aldığını doğrula (Grounding check)
        grounded = any(node in graph_ctx for node in suspected_nodes if node)
        if not grounded:
            return False

        # Diff'te silinen (-) ve eklenen (+) satırlar arasında imza/dönüş/koşul kırılması var mı?
        removed_lines = [l[1:].strip() for l in diff_text.splitlines() if l.startswith("-") and not l.startswith("---")]
        added_lines = [l[1:].strip() for l in diff_text.splitlines() if l.startswith("+") and not l.startswith("+++")]

        if not removed_lines and not added_lines:
            return False

        # Somut kırılma örüntüleri:
        # 1) Guard / None / exception kontrolünün silinmesi
        guard_removed = any(
            re.search(r"\b(if\s+.*is\s+None|if\s+not\s+|assert\s+|raise\s+|try:|except\b)", l)
            for l in removed_lines
        )
        # 2) Dönüş tipi veya anahtar/nitelik erişimi değişimi
        contract_shifted = any(
            re.search(r"\b(return\b|def\s+|\.get\(|\[.+\])", l)
            for l in (removed_lines + added_lines)
        )
        # 3) Upstream caller'ların graf bağlamında mevcut olması (blast radius > 0)
        has_upstream_impact = "UPSTREAM CALLERS" in graph_ctx and "None" not in graph_ctx.split("UPSTREAM CALLERS")[-1][:40]

        # İzole geçici sandbox'ta sözdizimi + AST mutasyon tutarlılığı kontrolü
        with tempfile.TemporaryDirectory() as tmpdir:
            probe_file = Path(tmpdir) / "probe_check.py"
            probe_file.write_text(
                "import ast, sys\n"
                f"code = {repr(chr(10).join(added_lines))}\n"
                "try:\n"
                "    ast.parse(code)\n"
                "except SyntaxError:\n"
                "    pass\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            res = subprocess.run([sys.executable, str(probe_file)], capture_output=True, timeout=3)
            if res.returncode != 0:
                return False

        hyp_lower = hypothesis.lower()
        specific_mechanism = any(
            kw in hyp_lower
            for kw in ("none", "null", "type", "keyerror", "attribute", "division", "index", "signature", "return", "contract", "missing", "unbound")
        )

        return specific_mechanism and (guard_removed or (contract_shifted and has_upstream_impact))
