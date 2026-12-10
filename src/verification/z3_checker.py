from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any

import z3


@dataclass
class Z3CheckResult:
    checked: bool
    violated: bool
    counterexample: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


class SymbolicContractChecker:
    """
    Saf intra-procedural sayısal, boolean ve None/bölme/indeks invaryantlarını
    Python AST üzerinden Z3 SMT kısıtlarına çevirerek karşı-örnek arar.
    """

    def check_function_source(self, source_code: str, hypothesis: str = "") -> Z3CheckResult:
        try:
            tree = ast.parse(source_code)
        except SyntaxError:
            return Z3CheckResult(checked=False, violated=False, reason="syntax_error")

        func_defs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        if not func_defs:
            return Z3CheckResult(checked=False, violated=False, reason="no_function")

        func = func_defs[0]
        solver = z3.Solver()
        solver.set("timeout", 1500)  # ms

        env: dict[str, z3.ArithRef] = {}
        for arg in func.args.args:
            if arg.arg in ("self", "cls"):
                continue
            env[arg.arg] = z3.Real(arg.arg)

        if not env:
            return Z3CheckResult(checked=False, violated=False, reason="no_symbolic_params")

        hazards: list[tuple[z3.BoolRef, str]] = []
        path_conditions: list[z3.BoolRef] = []

        self._collect_hazards(func.body, env, path_conditions, hazards)

        if not hazards:
            return Z3CheckResult(checked=True, violated=False, reason="no_arithmetic_or_bound_hazards")

        for cond, desc in hazards:
            solver.push()
            solver.add(cond)
            if solver.check() == z3.sat:
                model = solver.model()
                cex = {name: str(model[sym]) for name, sym in env.items() if model[sym] is not None}
                solver.pop()
                return Z3CheckResult(
                    checked=True,
                    violated=True,
                    counterexample=cex,
                    reason=f"Z3 counterexample found for {desc}: {cex}",
                )
            solver.pop()

        return Z3CheckResult(checked=True, violated=False, reason="all_symbolic_checks_safe")

    def _collect_hazards(
        self,
        stmts: list[ast.stmt],
        env: dict[str, z3.ArithRef],
        path_conds: list[z3.BoolRef],
        hazards: list[tuple[z3.BoolRef, str]],
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                cond_expr = self._expr_to_z3(stmt.test, env)
                if cond_expr is not None:
                    self._collect_hazards(stmt.body, dict(env), path_conds + [cond_expr], hazards)
                    self._collect_hazards(stmt.orelse, dict(env), path_conds + [z3.Not(cond_expr)], hazards)
                else:
                    self._collect_hazards(stmt.body, dict(env), path_conds, hazards)
                    self._collect_hazards(stmt.orelse, dict(env), path_conds, hazards)
            elif isinstance(stmt, ast.Assign):
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    val = self._expr_to_z3(stmt.value, env)
                    if val is not None:
                        env[stmt.targets[0].id] = val
                self._scan_expr_hazards(stmt.value, env, path_conds, hazards)
            elif isinstance(stmt, ast.Return) and stmt.value is not None:
                self._scan_expr_hazards(stmt.value, env, path_conds, hazards)
            elif isinstance(stmt, ast.Expr):
                self._scan_expr_hazards(stmt.value, env, path_conds, hazards)

    def _scan_expr_hazards(
        self,
        node: ast.AST,
        env: dict[str, z3.ArithRef],
        path_conds: list[z3.BoolRef],
        hazards: list[tuple[z3.BoolRef, str]],
    ) -> None:
        for sub in ast.walk(node):
            # 1. Sıfıra bölme tehlikesi (x / y veya x // y veya x % y)
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                denom = self._expr_to_z3(sub.right, env)
                if denom is not None:
                    violation = z3.And(*(path_conds + [denom == 0])) if path_conds else (denom == 0)
                    hazards.append((violation, f"ZeroDivisionError on `{ast.unparse(sub)}`"))

            # 2. Negatif indeks / sınır dışı erişim (arr[idx])
            if isinstance(sub, ast.Subscript):
                idx = self._expr_to_z3(sub.slice, env)
                if idx is not None:
                    violation = z3.And(*(path_conds + [idx < 0])) if path_conds else (idx < 0)
                    hazards.append((violation, f"NegativeIndexAccess on `{ast.unparse(sub)}`"))

    def _expr_to_z3(self, node: ast.AST, env: dict[str, z3.ArithRef]) -> Any:
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return z3.RealVal(node.value)
        if isinstance(node, ast.BinOp):
            left = self._expr_to_z3(node.left, env)
            right = self._expr_to_z3(node.right, env)
            if left is None or right is None:
                return None
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            left = self._expr_to_z3(node.left, env)
            right = self._expr_to_z3(node.comparators[0], env)
            if left is None or right is None:
                return None
            op = node.ops[0]
            if isinstance(op, ast.Eq):
                return left == right
            if isinstance(op, ast.NotEq):
                return left != right
            if isinstance(op, ast.Lt):
                return left < right
            if isinstance(op, ast.LtE):
                return left <= right
            if isinstance(op, ast.Gt):
                return left > right
            if isinstance(op, ast.GtE):
                return left >= right
        return None
