from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from datasets import load_dataset
from unidiff import PatchSet

from src.graph_engine.blast_radius import BlastRadiusAnalyzer
from src.graph_engine.builder import MultiLayerCodeGraph


@dataclass
class RiskSample:
    """Eğitim ve değerlendirme için tek bir PR örneği."""
    sample_id: str
    repo: str
    label: int                      # 1 = Bug-Inducing PR, 0 = Clean PR
    diff_text: str                  # İncelenecek PR diff'i
    graph_tree_context: str         # Katman 2 Graph-to-Tree özeti
    structural_metrics: dict[str, Any]
    ground_truth_files: list[str]
    ground_truth_nodes: list[str]   # Hata varsa (label=1) gerçek kırılan AST düğümleri
    fail_to_pass_tests: list[str]


def _extract_python_files(diff_text: str) -> list[str]:
    files: list[str] = []
    try:
        patch = PatchSet(diff_text)
    except Exception:
        return files
    for pf in patch:
        rel = pf.path[2:] if pf.path.startswith(("a/", "b/")) else pf.path
        if rel.endswith(".py") and "/tests/" not in f"/{rel}/" and not Path(rel).name.startswith("test_"):
            files.append(rel)
    return list(dict.fromkeys(files))


def _compute_churn_map(repo_dir: Path, max_commits: int = 100) -> dict[str, int]:
    log_out = subprocess.check_output(
        ["git", "-C", str(repo_dir), "log", "-n", str(max_commits), "--name-only", "--pretty=format:"],
        text=True,
        errors="ignore",
    )
    churn: dict[str, int] = {}
    for line in log_out.splitlines():
        line = line.strip()
        if line.endswith(".py"):
            churn[line] = churn.get(line, 0) + 1
    return churn


def _mine_clean_commits(repo_dir: Path, repo_name: str, limit: int = 12) -> list[tuple[str, str, str]]:
    """
    Git geçmişinden bug-fix olmayan (clean) Python commit'lerini çeker.
    Dönüş: [(commit_sha, parent_sha, diff_text), ...]
    """
    log_out = subprocess.check_output(
        ["git", "-C", str(repo_dir), "log", "--no-merges", "-n", "120", "--pretty=format:%H|||%P|||%s"],
        text=True,
        errors="ignore",
    )
    clean_candidates: list[tuple[str, str, str]] = []
    bug_keywords = re.compile(r"\b(fix|bug|error|crash|issue|revert|regression|broken|hotfix)\b", re.I)

    for row in log_out.splitlines():
        parts = row.split("|||", 2)
        if len(parts) != 3:
            continue
        sha, parents, subject = parts
        parent_list = parents.strip().split()
        if len(parent_list) != 1:
            continue
        if bug_keywords.search(subject):
            continue

        parent_sha = parent_list[0]
        diff_text = subprocess.check_output(
            ["git", "-C", str(repo_dir), "diff", parent_sha, sha, "--", "*.py"],
            text=True,
            errors="ignore",
        )
        py_files = _extract_python_files(diff_text)
        # Çok küçük (1 satır) veya devasa refactor olmayan orta ölçekli temiz PR'ları seç
        if 1 <= len(py_files) <= 4 and 150 <= len(diff_text) <= 4500:
            clean_candidates.append((sha, parent_sha, diff_text))
        if len(clean_candidates) >= limit:
            break

    return clean_candidates


def build_benchmark_dataset(
    target_repos: list[str],
    buggy_per_repo: int = 8,
    clean_per_repo: int = 8,
    output_path: str = "data/benchmark_dataset.jsonl",
) -> list[RiskSample]:
    print("SWE-bench Verified yükleniyor...")
    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")

    samples: list[RiskSample] = []
    repos_root = Path("repos")
    repos_root.mkdir(parents=True, exist_ok=True)

    for repo_name in target_repos:
        local_repo = repos_root / repo_name.replace("/", "__")
        if not local_repo.exists():
            print(f"Klonlanıyor: {repo_name}...")
            subprocess.run(["git", "clone", "-q", f"https://github.com/{repo_name}.git", str(local_repo)], check=True)

        # 1. POZİTİF ÖRNEKLER (Bug-Inducing via Reverse-Patch, label = 1)
        repo_bugs = [r for r in ds if r["repo"] == repo_name][:buggy_per_repo]
        print(f"[{repo_name}] {len(repo_bugs)} adet Bug-Inducing (Reverse-Patch) örneği işleniyor...")

        for row in repo_bugs:
            instance_id = row["instance_id"]
            base_commit = row["base_commit"]
            fix_patch = row["patch"]
            f2p_tests = json.loads(row["FAIL_TO_PASS"]) if isinstance(row["FAIL_TO_PASS"], str) else row["FAIL_TO_PASS"]

            subprocess.run(["git", "-C", str(local_repo), "checkout", "-q", "-f", base_commit], check=True)
            subprocess.run(["git", "-C", str(local_repo), "clean", "-fdq"], check=True)

            # Önce fix_patch'i uygula -> burası "temiz ebeveyn kod (S_{t-1})" olur
            apply_proc = subprocess.run(
                ["git", "-C", str(local_repo), "apply", "--whitespace=nowarn"],
                input=fix_patch,
                text=True,
                capture_output=True,
            )
            if apply_proc.returncode != 0:
                continue

            # Ters diff (git diff -R): Temiz koddan hatalı koda geçiş diff'i (incoming PR)
            bug_inducing_diff = subprocess.check_output(
                ["git", "-C", str(local_repo), "diff", "-R"],
                text=True,
                errors="ignore",
            )
            if not bug_inducing_diff.strip():
                continue

            # S_{t-1} (temiz) kod tabanı üzerinde L4 grafını kur
            churn_map = _compute_churn_map(local_repo)
            cg = MultiLayerCodeGraph.build_from_repo(local_repo, churn_counts=churn_map)
            analyzer = BlastRadiusAnalyzer(cg, max_upstream_hops=2)
            report = analyzer.analyze_diff(bug_inducing_diff)

            if not report.seed_nodes:
                continue

            samples.append(
                RiskSample(
                    sample_id=f"bug::{instance_id}",
                    repo=repo_name,
                    label=1,
                    diff_text=bug_inducing_diff[:6000],
                    graph_tree_context=report.serialized_tree,
                    structural_metrics=report.structural_metrics,
                    ground_truth_files=_extract_python_files(bug_inducing_diff),
                    ground_truth_nodes=list(report.seed_nodes),
                    fail_to_pass_tests=f2p_tests[:5],
                )
            )

        # 2. NEGATİF ÖRNEKLER (Clean PR Commits, label = 0)
        print(f"[{repo_name}] Temiz (Clean) PR commit'leri taranıyor...")
        clean_commits = _mine_clean_commits(local_repo, repo_name, limit=clean_per_repo)
        for sha, parent_sha, clean_diff in clean_commits:
            subprocess.run(["git", "-C", str(local_repo), "checkout", "-q", "-f", parent_sha], check=True)
            subprocess.run(["git", "-C", str(local_repo), "clean", "-fdq"], check=True)

            churn_map = _compute_churn_map(local_repo)
            cg = MultiLayerCodeGraph.build_from_repo(local_repo, churn_counts=churn_map)
            analyzer = BlastRadiusAnalyzer(cg, max_upstream_hops=2)
            report = analyzer.analyze_diff(clean_diff)

            if not report.seed_nodes:
                continue

            samples.append(
                RiskSample(
                    sample_id=f"clean::{repo_name.replace('/', '__')}-{sha[:8]}",
                    repo=repo_name,
                    label=0,
                    diff_text=clean_diff[:6000],
                    graph_tree_context=report.serialized_tree,
                    structural_metrics=report.structural_metrics,
                    ground_truth_files=[],
                    ground_truth_nodes=[],
                    fail_to_pass_tests=[],
                )
            )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")

    print(f"\nTamamlandı! Toplam {len(samples)} örnek '{output_path}' dosyasına yazıldı.")
    print(f"Dağılım -> Buggy (label=1): {sum(s.label == 1 for s in samples)} | Clean (label=0): {sum(s.label == 0 for s in samples)}")
    return samples


if __name__ == "__main__":
    repos = ["psf/requests", "pallets/flask", "pytest-dev/pytest", "scikit-learn/scikit-learn"]
    build_benchmark_dataset(repos, buggy_per_repo=8, clean_per_repo=8)
