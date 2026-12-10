import subprocess
from pathlib import Path
import pandas as pd
from datasets import load_dataset

from src.graph_engine.blast_radius import BlastRadiusAnalyzer
from src.graph_engine.builder import MultiLayerCodeGraph

print("1. SWE-bench Verified veri seti yükleniyor...")
ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")

target_repos = ["psf/requests", "pallets/flask"]
samples = [row for row in ds if row["repo"] in target_repos][:8]
print(f"Seçilen örnek sayısı: {len(samples)} ({target_repos})")

repo_cache: dict[str, Path] = {}
results = []
sample_tree_to_display = None

for idx, row in enumerate(samples):
    repo_name = row["repo"]
    base_commit = row["base_commit"]
    instance_id = row["instance_id"]
    patch_diff = row["patch"]  # Gerçek PR değişikliği (ground-truth diff)

    local_repo = Path("/content/repos") / repo_name.replace("/", "__")
    if not local_repo.exists():
        local_repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "-q", f"https://github.com/{repo_name}.git", str(local_repo)],
            check=True,
        )

    # Görevin tam base_commit anına dön
    subprocess.run(["git", "-C", str(local_repo), "checkout", "-q", "-f", base_commit], check=True)

    # Git geçmişinden dosya başına son 100 commit'teki değişiklik sıklığını (churn) çıkar
    log_out = subprocess.check_output(
        ["git", "-C", str(local_repo), "log", "-n", "100", "--name-only", "--pretty=format:"],
        text=True,
    )
    churn_map: dict[str, int] = {}
    for line in log_out.splitlines():
        if line.endswith(".py"):
            churn_map[line.strip()] = churn_map.get(line.strip(), 0) + 1

    # 3 Farklı Graf Seviyesini İnşa Et ve Kıyasla
    levels = [
        ("Seviye 1: Call-Only", False, False),
        ("Seviye 2: + Data-Flow", True, False),
        ("Seviye 3: + Data-Flow & Tests", True, True),
    ]

    row_stats = {"instance_id": instance_id, "repo": repo_name}
    for level_name, df_flag, test_flag in levels:
        cg = MultiLayerCodeGraph.build_from_repo(
            local_repo,
            include_dataflow=df_flag,
            include_tests=test_flag,
            churn_counts=churn_map,
        )
        analyzer = BlastRadiusAnalyzer(cg, max_upstream_hops=2)
        report = analyzer.analyze_diff(patch_diff)

        row_stats[f"{level_name} | BlastSize"] = report.structural_metrics["blast_size"]
        row_stats[f"{level_name} | Files"] = report.structural_metrics["impacted_file_count"]
        if test_flag:
            row_stats["UncoveredRatio"] = report.structural_metrics["uncovered_ratio"]
            row_stats["MaxFanIn"] = report.structural_metrics["max_fan_in"]
            if sample_tree_to_display is None and report.structural_metrics["blast_size"] > 1:
                sample_tree_to_display = (instance_id, report.serialized_tree)

    results.append(row_stats)

df = pd.DataFrame(results)
print("\n=== SEVİYE 1 vs SEVİYE 2 vs SEVİYE 3 GRAF KARŞILAŞTIRMASI ===")
print(df.to_string(index=False))

if sample_tree_to_display:
    print(f"\n=== ÖRNEK GRAPH-TO-TREE ÇIKTISI ({sample_tree_to_display[0]}) ===")
    print(sample_tree_to_display[1])
