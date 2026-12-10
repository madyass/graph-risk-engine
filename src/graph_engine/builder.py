from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
import networkx as nx


@dataclass(frozen=True)
class CodeEntity:
    """Kod tabanındaki sınıf, fonksiyon veya metot düğümü."""
    node_id: str
    file_path: str
    qualname: str
    kind: str
    start_line: int
    end_line: int
    signature: str
    is_test: bool = False
    bases: tuple[str, ...] = ()
    return_annotation: str | None = None


class _RepositoryASTVisitor(ast.NodeVisitor):
    """Python dosyasından düğümleri, çağrıları, kalıtımı ve yönlü veri akışını çıkarır."""

    def __init__(self, rel_path: str, source: str) -> None:
        self.rel_path = rel_path
        self.is_test_file = (
            Path(rel_path).name.startswith("test_")
            or Path(rel_path).name.endswith("_test.py")
            or "/tests/" in f"/{rel_path}/"
        )
        self.entities: list[CodeEntity] = []
        self.raw_calls: list[tuple[str, str, int]] = []
        self.dataflow_pairs: list[tuple[str, str, str, int]] = []
        self.attr_writes: list[tuple[str, str, int]] = []
        self.attr_reads: list[tuple[str, str, int]] = []

        self._class_stack: list[str] = []
        self._func_stack: list[str] = []
        self._var_producers: dict[str, str] = {}

    def _current_scope_id(self) -> str | None:
        if not self._func_stack:
            return None
        prefix = ".".join(self._class_stack + self._func_stack)
        return f"{self.rel_path}::{prefix}"

    @staticmethod
    def _format_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        args = [a.arg for a in node.args.args]
        ret = f" -> {ast.unparse(node.returns)}" if getattr(node, "returns", None) else ""
        return f"def {node.name}({', '.join(args)}){ret}"

    @staticmethod
    def _extract_call_name(call_node: ast.Call) -> str | None:
        func = call_node.func
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            return func.attr
        return None

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        qual = ".".join(self._class_stack)
        bases = tuple(ast.unparse(b).split(".")[-1] for b in node.bases)
        self.entities.append(
            CodeEntity(
                node_id=f"{self.rel_path}::{qual}",
                file_path=self.rel_path,
                qualname=qual,
                kind="class",
                start_line=node.lineno,
                end_line=getattr(node, "end_lineno", node.lineno),
                signature=f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}",
                is_test=self.is_test_file,
                bases=bases,
            )
        )
        self.generic_visit(node)
        self._class_stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._func_stack.append(node.name)
        qual = ".".join(self._class_stack + self._func_stack)
        node_id = f"{self.rel_path}::{qual}"
        kind = "method" if self._class_stack else "function"
        is_test = self.is_test_file or node.name.startswith("test_")
        ret_ann = ast.unparse(node.returns) if getattr(node, "returns", None) else None

        self.entities.append(
            CodeEntity(
                node_id=node_id,
                file_path=self.rel_path,
                qualname=qual,
                kind=kind,
                start_line=node.lineno,
                end_line=getattr(node, "end_lineno", node.lineno),
                signature=self._format_signature(node),
                is_test=is_test,
                return_annotation=ret_ann,
            )
        )
        old_producers = dict(self._var_producers)
        self._var_producers = {}
        self.generic_visit(node)
        self._var_producers = old_producers
        self._func_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        scope_id = self._current_scope_id()
        if scope_id:
            if isinstance(node.value, ast.Call):
                prod_name = self._extract_call_name(node.value)
                if prod_name:
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            self._var_producers[target.id] = prod_name

            # __init__ dışındaki gerçek durum mutasyonlarını (Writer) kaydet
            is_init = self._func_stack and self._func_stack[-1] == "__init__"
            if not is_init:
                for target in node.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                        and self._class_stack
                    ):
                        shared_key = f"{self._class_stack[-1]}.{target.attr}"
                        self.attr_writes.append((scope_id, shared_key, node.lineno))
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        scope_id = self._current_scope_id()
        if (
            scope_id
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and self._class_stack
        ):
            shared_key = f"{self._class_stack[-1]}.{node.attr}"
            self.attr_reads.append((scope_id, shared_key, node.lineno))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        scope_id = self._current_scope_id()
        callee_name = self._extract_call_name(node)
        if scope_id and callee_name:
            self.raw_calls.append((scope_id, callee_name, node.lineno))
            for arg in node.args:
                if isinstance(arg, ast.Name) and arg.id in self._var_producers:
                    producer = self._var_producers[arg.id]
                    if producer != callee_name:
                        self.dataflow_pairs.append((producer, callee_name, arg.id, node.lineno))
        self.generic_visit(node)


@dataclass
class MultiLayerCodeGraph:
    """
    4 Seviyeli Kod Bağımlılık Grafiği:
      - Level 1: CALLS (Çağrı Grafiği)
      - Level 2: + DATA_FLOW (Yönlü Return->Arg ve Writer->Reader State akışı)
      - Level 3: + INHERITS (Sınıf kalıtımı ve polimorfik metot override yayılımı)
      - Level 4: + TESTS & CHURN (Test kapsama bağları ve tarihsel değişiklik sıklığı)
    """
    graph: nx.DiGraph = field(default_factory=nx.DiGraph)
    entities: dict[str, CodeEntity] = field(default_factory=dict)
    short_name_index: dict[str, list[str]] = field(default_factory=dict)
    source_cache: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def build_from_repo(
        cls,
        repo_dir: str | Path,
        include_dataflow: bool = True,
        include_inheritance: bool = True,
        include_tests: bool = True,
        churn_counts: dict[str, int] | None = None,
    ) -> MultiLayerCodeGraph:
        root = Path(repo_dir)
        mcg = cls()
        churn = churn_counts or {}

        all_calls: list[tuple[str, str, int]] = []
        all_df: list[tuple[str, str, str, int]] = []
        writes_by_key: dict[str, list[tuple[str, int]]] = {}
        reads_by_key: dict[str, list[tuple[str, int]]] = {}
        classes_by_name: dict[str, list[CodeEntity]] = {}

        for py_file in sorted(root.rglob("*.py")):
            rel = py_file.relative_to(root).as_posix()
            if any(part.startswith(".") or part in {"venv", ".venv", "__pycache__", "build", "dist"} for part in py_file.parts):
                continue
            try:
                source = py_file.read_text(encoding="utf-8", errors="ignore")
                tree = ast.parse(source, filename=rel)
            except SyntaxError:
                continue

            mcg.source_cache[rel] = source.splitlines()
            visitor = _RepositoryASTVisitor(rel, source)
            visitor.visit(tree)

            for ent in visitor.entities:
                mcg.entities[ent.node_id] = ent
                short = ent.qualname.split(".")[-1]
                mcg.short_name_index.setdefault(short, []).append(ent.node_id)
                if ent.kind == "class":
                    classes_by_name.setdefault(short, []).append(ent)
                mcg.graph.add_node(
                    ent.node_id,
                    file_path=ent.file_path,
                    qualname=ent.qualname,
                    kind=ent.kind,
                    start_line=ent.start_line,
                    end_line=ent.end_line,
                    signature=ent.signature,
                    is_test=ent.is_test,
                    churn=churn.get(ent.file_path, 0),
                )

            all_calls.extend(visitor.raw_calls)
            all_df.extend(visitor.dataflow_pairs)
            for writer_id, key, ln in visitor.attr_writes:
                writes_by_key.setdefault(key, []).append((writer_id, ln))
            for reader_id, key, ln in visitor.attr_reads:
                reads_by_key.setdefault(key, []).append((reader_id, ln))

        # Katman 1: CALLS ve Katman 4: TESTS
        for caller_id, callee_short, lineno in all_calls:
            caller_ent = mcg.entities.get(caller_id)
            if not caller_ent:
                continue
            targets = mcg._resolve_targets(caller_ent, callee_short)
            for target_id in targets:
                if target_id == caller_id:
                    continue
                if caller_ent.is_test and include_tests:
                    mcg._add_typed_edge(caller_id, target_id, "TESTS", lineno=lineno)
                elif not caller_ent.is_test:
                    mcg._add_typed_edge(caller_id, target_id, "CALLS", lineno=lineno)

        # Katman 2: Yönlü DATA_FLOW (Producer -> Consumer & Writer -> Reader)
        if include_dataflow:
            for prod_short, cons_short, var_name, lineno in all_df:
                prod_ids = mcg.short_name_index.get(prod_short, [])[:3]
                cons_ids = mcg.short_name_index.get(cons_short, [])[:3]
                for p_id in prod_ids:
                    for c_id in cons_ids:
                        if p_id != c_id and not mcg.entities[p_id].is_test and not mcg.entities[c_id].is_test:
                            mcg._add_typed_edge(p_id, c_id, "DATA_FLOW", lineno=lineno, detail=f"var:{var_name}")

            for shared_key, writers in writes_by_key.items():
                readers = reads_by_key.get(shared_key, [])
                for w_id, _ in writers:
                    for r_id, r_ln in readers:
                        if w_id != r_id and not mcg.entities[w_id].is_test and not mcg.entities[r_id].is_test:
                            mcg._add_typed_edge(w_id, r_id, "DATA_FLOW", lineno=r_ln, detail=f"state:{shared_key}")

        # Katman 3: INHERITS & Method Override Propagation
        if include_inheritance:
            methods_by_class: dict[str, dict[str, str]] = {}
            for ent in mcg.entities.values():
                if ent.kind == "method" and "." in ent.qualname and not ent.is_test:
                    cls_qual, meth_name = ent.qualname.rsplit(".", 1)
                    cls_node_id = f"{ent.file_path}::{cls_qual}"
                    methods_by_class.setdefault(cls_node_id, {})[meth_name] = ent.node_id

            for sub_ent in mcg.entities.values():
                if sub_ent.kind != "class" or sub_ent.is_test:
                    continue
                sub_methods = methods_by_class.get(sub_ent.node_id, {})
                for base_short in sub_ent.bases:
                    for base_ent in classes_by_name.get(base_short, []):
                        if base_ent.node_id == sub_ent.node_id:
                            continue
                        base_methods = methods_by_class.get(base_ent.node_id, {})
                        for meth_name, base_m_id in base_methods.items():
                            if meth_name in sub_methods:
                                sub_m_id = sub_methods[meth_name]
                                # Üst sınıf metodu değişirse alt sınıf override'ı doğrudan etkilenir
                                mcg._add_typed_edge(
                                    sub_m_id,
                                    base_m_id,
                                    "INHERITS",
                                    lineno=sub_ent.start_line,
                                    detail=f"override:{meth_name}",
                                )

        return mcg

    def _resolve_targets(self, caller: CodeEntity, callee_short: str) -> list[str]:
        candidates = self.short_name_index.get(callee_short, [])
        if not candidates:
            return []
        same_file = [c for c in candidates if self.entities[c].file_path == caller.file_path]
        if same_file:
            return same_file[:3]
        return candidates[:4]

    def _add_typed_edge(self, u: str, v: str, edge_type: str, lineno: int, detail: str = "") -> None:
        if self.graph.has_edge(u, v):
            self.graph[u][v]["types"].add(edge_type)
            if detail:
                self.graph[u][v]["details"].add(detail)
        else:
            self.graph.add_edge(
                u,
                v,
                types={edge_type},
                lineno=lineno,
                details={detail} if detail else set(),
            )
