import json
import subprocess
from pathlib import Path
import pandas as pd
from datasets import load_dataset
from unidiff import PatchSet
from src.graph_engine.blast_radius import BlastRadiusAnalyzer
from src.graph_engine.builder import MultiLayerCodeGraph

print("1. SWE-bench Verified veri seti yükleniyor...")
ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")

target_repos = ["psf/requests", "pallets/flask", "pytest-dev/pytest", "scikit-learn/scikit-learn"]
samples = []
for repo in target_repos:
    repo_rows = [r for r in ds if r["repo"] == repo][:4]
    samples.extend(repo_rows)

print(f"Toplam test örneği: {len(samples)} ({target_repos})")

def get_patch_files(diff_text: str) -> set[str]:
    files = set()
    for pf in PatchSet(diff_text):
        p = pf.path[2:] if pf.path.startswith(("a/", "b/")) else pf.path
        if p.endswith(".py"):
            files.add(p)
    return files

results = []
saved_graphs_for_viz = []

for row in samples:
    repo_name = row["repo"]
    base_commit = row["base_commit"]
    instance_id = row["instance_id"]
    patch_diff = row["patch"]

    local_repo = Path("repos") / repo_name.replace("/", "__")
    if not local_repo.exists():
        local_repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", f"https://github.com/{repo_name}.git", str(local_repo)], check=True)

    subprocess.run(["git", "-C", str(local_repo), "checkout", "-q", "-f", base_commit], check=True)

    log_out = subprocess.check_output(
        ["git", "-C", str(local_repo), "log", "-n", "100", "--name-only", "--pretty=format:"],
        text=True,
    )
    churn_map: dict[str, int] = {}
    for line in log_out.splitlines():
        if line.endswith(".py"):
            churn_map[line.strip()] = churn_map.get(line.strip(), 0) + 1

    # 4 Farklı Graf Mimarisi Seviyesi
    configs = [
        ("L1_CallOnly", False, False, False),
        ("L2_DataFlow", True, False, False),
        ("L3_Inherit", True, True, False),
        ("L4_FullPrior", True, True, True),
    ]

    # Çok dosyalı diff'lerde Cross-File Recall testi:
    # Dosyalardan birini "değişen kaynak (input diff)" kabul edip diğer bozulan dosyaları
    # grafın yakalayıp yakalayamadığını ölçüyoruz!
    patch_obj = PatchSet(patch_diff)
    py_patches = [pf for pf in patch_obj if (pf.path[2:] if pf.path.startswith(("a/", "b/")) else pf.path).endswith(".py")]
    single_file_diff = str(py_patches[0]) if len(py_patches) >= 2 else None
    hidden_target_files = get_patch_files(patch_diff) - get_patch_files(single_file_diff) if single_file_diff else set()

    row_stats = {
        "instance_id": instance_id,
        "repo": repo_name,
        "is_multifile": len(hidden_target_files) > 0,
    }

    for level_name, df_flag, inh_flag, test_flag in configs:
        cg = MultiLayerCodeGraph.build_from_repo(
            local_repo,
            include_dataflow=df_flag,
            include_inheritance=inh_flag,
            include_tests=test_flag,
            churn_counts=churn_map,
        )
        analyzer = BlastRadiusAnalyzer(cg, max_upstream_hops=2)
        report = analyzer.analyze_diff(patch_diff)

        row_stats[f"{level_name}_Nodes"] = report.structural_metrics["blast_size"]
        row_stats[f"{level_name}_Files"] = report.structural_metrics["impacted_file_count"]

        # Cross-file recall testi (varsa)
        if single_file_diff and hidden_target_files:
            probe_report = analyzer.analyze_diff(single_file_diff)
            hits = len(hidden_target_files & set(probe_report.impacted_files))
            row_stats[f"{level_name}_CrossRecall"] = round(hits / len(hidden_target_files), 2)

        if level_name == "L4_FullPrior":
            row_stats["Uncovered"] = report.structural_metrics["uncovered_ratio"]
            row_stats["StaticRisk"] = report.structural_metrics["static_risk_score"]

            # Görselleştirme için ilginç alt grafları kaydet (4 <= nodes <= 25)
            if 4 <= report.structural_metrics["blast_size"] <= 25 and len(saved_graphs_for_viz) < 3:
                sub = cg.graph.subgraph(report.impacted_nodes)
                nodes_json = [
                    {
                        "id": n,
                        "label": n.split("::")[-1],
                        "file": cg.entities[n].file_path,
                        "hop": report.hop_distances.get(n, 0),
                        "churn": cg.graph.nodes[n].get("churn", 0),
                    }
                    for n in sub.nodes()
                ]
                edges_json = [
                    {
                        "source": u,
                        "target": v,
                        "types": sorted(d["types"]),
                        "details": sorted(d["details"]),
                    }
                    for u, v, d in sub.edges(data=True)
                ]
                saved_graphs_for_viz.append({
                    "instance_id": instance_id,
                    "repo": repo_name,
                    "metrics": report.structural_metrics,
                    "nodes": nodes_json,
                    "edges": edges_json,
                })

    results.append(row_stats)

df = pd.DataFrame(results)
print("\n=== 4-SEVİYELİ GRAF MİMARİSİ KARŞILAŞTIRMASI ===")
print(df.to_string(index=False))

print("\n=== ORTALAMA METRİKLER (L1 vs L2 vs L3 vs L4) ===")
summary_cols = [c for c in df.columns if c.endswith(("_Nodes", "_Files", "_CrossRecall"))]
print(df[summary_cols].mean(numeric_only=True).round(3).to_string())

Path("data").mkdir(exist_ok=True)
Path("data/viz_subgraphs.json").write_text(json.dumps(saved_graphs_for_viz, indent=2), encoding="utf-8")
print(f"\nGörselleştirme için {len(saved_graphs_for_viz)} adet alt graf 'data/viz_subgraphs.json' dosyasına kaydedildi.")
