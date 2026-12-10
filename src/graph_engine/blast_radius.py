from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

from unidiff import PatchSet

from src.graph_engine.builder import CodeEntity, MultiLayerCodeGraph


@dataclass(frozen=True)
class BlastRadiusReport:
    """Bir PR diff'inin graf üzerindeki etki yarıçapı ve deterministik risk metrikleri."""
    seed_nodes: tuple[str, ...]
    impacted_nodes: tuple[str, ...]
    impacted_files: tuple[str, ...]
    hop_distances: dict[str, int]
    structural_metrics: dict[str, Any]
    serialized_tree: str


class BlastRadiusAnalyzer:
    """
    Git diff -> Çekirdek AST düğümleri (V_delta) -> k-hop Blast Radius (G_delta)
    -> Hub düğüm budamalı Graph-to-Tree bağlam çıktısı.
    """

    def __init__(self, code_graph: MultiLayerCodeGraph, max_upstream_hops: int = 2, hub_degree_cap: int = 25) -> None:
        self.cg = code_graph
        self.max_upstream_hops = max_upstream_hops
        self.hub_degree_cap = hub_degree_cap

    def map_diff_to_nodes(self, unified_diff: str) -> list[str]:
        """Unified diff içindeki değişen satır aralıklarını AST fonksiyon/sınıf düğümlerine eşler."""
        patch = PatchSet(unified_diff)
        matched: list[str] = []

        for patched_file in patch:
            rel_path = patched_file.path
            if rel_path.startswith(("a/", "b/")):
                rel_path = rel_path[2:]
            if not rel_path.endswith(".py"):
                continue

            changed_lines: set[int] = set()
            for hunk in patched_file:
                for line in hunk:
                    if line.is_removed and line.source_line_no:
                        changed_lines.add(line.source_line_no)
                    elif line.is_added and line.target_line_no:
                        changed_lines.add(line.target_line_no)

            file_entities = [
                ent for ent in self.cg.entities.values()
                if ent.file_path == rel_path and ent.kind in {"function", "method"}
            ]
            for ent in file_entities:
                if any(ent.start_line <= ln <= ent.end_line for ln in changed_lines):
                    matched.append(ent.node_id)

        return list(dict.fromkeys(matched))

    def analyze_diff(self, unified_diff: str) -> BlastRadiusReport:
        seeds = self.map_diff_to_nodes(unified_diff)
        if not seeds:
            return BlastRadiusReport(
                seed_nodes=(),
                impacted_nodes=(),
                impacted_files=(),
                hop_distances={},
                structural_metrics={"blast_size": 0, "uncovered_ratio": 0.0, "max_fan_in": 0},
                serialized_tree="[NO PYTHON FUNCTION NODES MATCHED IN DIFF]",
            )

        hop_dist: dict[str, int] = {s: 0 for s in seeds}
        queue: deque[tuple[str, int]] = deque((s, 0) for s in seeds)

        # Upstream BFS: Kimler bu değişen düğümleri çağırıyor veya veri akışıyla tüketiyor?
        while queue:
            curr, dist = queue.popleft()
            if dist >= self.max_upstream_hops:
                continue
            for pred in self.cg.graph.predecessors(curr):
                pred_ent = self.cg.entities.get(pred)
                if not pred_ent or pred_ent.is_test:
                    continue
                edge_types = self.cg.graph[pred][curr]["types"]
                if not (edge_types & {"CALLS", "DATA_FLOW"}):
                    continue
                # Çok sık çağrılan utility/hub düğümlerin patlama yarıçapını şişirmesini önle
                if self.cg.graph.in_degree(pred) > self.hub_degree_cap:
                    continue
                if pred not in hop_dist:
                    hop_dist[pred] = dist + 1
                    queue.append((pred, dist + 1))

        # Downstream 1-hop: Değişen fonksiyonların doğrudan bağımlı olduğu alt fonksiyonlar
        downstream_nodes: list[str] = []
        for s in seeds:
            for succ in self.cg.graph.successors(s):
                succ_ent = self.cg.entities.get(succ)
                if succ_ent and not succ_ent.is_test and succ not in hop_dist:
                    downstream_nodes.append(succ)

        impacted_all = list(hop_dist.keys())
        impacted_files = tuple(sorted({self.cg.entities[n].file_path for n in impacted_all}))

        # Deterministik yapısal risk metrikleri
        uncovered = 0
        max_fan_in = 0
        total_churn = 0
        for nid in impacted_all:
            covering_tests = [
                p for p in self.cg.graph.predecessors(nid)
                if "TESTS" in self.cg.graph[p][nid]["types"]
            ]
            if not covering_tests:
                uncovered += 1
            fan_in = sum(
                1 for p in self.cg.graph.predecessors(nid)
                if not self.cg.entities[p].is_test
            )
            max_fan_in = max(max_fan_in, fan_in)
            total_churn += self.cg.graph.nodes[nid].get("churn", 0)

        metrics = {
            "seed_count": len(seeds),
            "blast_size": len(impacted_all),
            "impacted_file_count": len(impacted_files),
            "uncovered_ratio": round(uncovered / max(1, len(impacted_all)), 3),
            "max_fan_in": max_fan_in,
            "cumulative_churn": total_churn,
        }

        tree_text = self._serialize_tree(seeds, hop_dist, downstream_nodes[:8], metrics)
        return BlastRadiusReport(
            seed_nodes=tuple(seeds),
            impacted_nodes=tuple(impacted_all),
            impacted_files=impacted_files,
            hop_distances=hop_dist,
            structural_metrics=metrics,
            serialized_tree=tree_text,
        )

    def _get_code_snippet(self, ent: CodeEntity, max_lines: int = 12) -> str:
        lines = self.cg.source_cache.get(ent.file_path, [])
        if not lines:
            return ent.signature
        start = max(0, ent.start_line - 1)
        end = min(len(lines), min(ent.end_line, start + max_lines))
        return "\n".join(f"    {i+1}: {lines[i]}" for i in range(start, end))

    def _serialize_tree(
        self,
        seeds: list[str],
        hop_dist: dict[str, int],
        downstream: list[str],
        metrics: dict[str, Any],
    ) -> str:
        out = [
            "=== BLAST-RADIUS & STRUCTURAL RISK SUMMARY ===",
            f"Metrics: BlastSize={metrics['blast_size']} | Files={metrics['impacted_file_count']} "
            f"| UncoveredRatio={metrics['uncovered_ratio']:.1%} | MaxFanIn={metrics['max_fan_in']}",
            "\n[LAYER 0: MODIFIED SEED ENTITIES (FULL PREVIEW)]",
        ]
        for s in seeds:
            ent = self.cg.entities[s]
            out.append(f"* {ent.node_id} (lines {ent.start_line}-{ent.end_line}) :: {ent.signature}")
            out.append(self._get_code_snippet(ent, max_lines=14))

        hop1 = [n for n, d in hop_dist.items() if d == 1]
        if hop1:
            out.append("\n[LAYER 1: DIRECT UPSTREAM CALLERS & DATA-FLOW CONSUMERS (1-HOP)]")
            for n in hop1[:10]:
                ent = self.cg.entities[n]
                edge_info = []
                for s in seeds:
                    if self.cg.graph.has_edge(n, s):
                        edata = self.cg.graph[n][s]
                        edge_info.append(f"{sorted(edata['types'])} {sorted(edata['details'])}")
                out.append(f"  ├── {ent.node_id} :: {ent.signature} | Edge={'; '.join(edge_info)}")

        hop2 = [n for n, d in hop_dist.items() if d >= 2]
        if hop2:
            out.append("\n[LAYER 2: TRANSITIVE UPSTREAM IMPACT (2-HOP SIGNATURES)]")
            for n in hop2[:12]:
                ent = self.cg.entities[n]
                out.append(f"  └── {ent.node_id} :: {ent.signature}")

        if downstream:
            out.append("\n[DOWNSTREAM CALLEES (1-HOP CONTRACTS)]")
            for n in downstream:
                ent = self.cg.entities[n]
                out.append(f"  └── {ent.node_id} :: {ent.signature}")

        return "\n".join(out)
