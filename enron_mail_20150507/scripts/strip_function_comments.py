from __future__ import annotations

import ast
import io
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"venv", ".venv", "not_required", "lib", "mlruns", "__pycache__", ".git"}
KEEP_PREFIXES = ("noqa", "type:", "pragma", "fmt:", "pylint", "mypy", "region", "endregion")


def _keep_comment(text: str) -> bool:
    t = text.strip().lstrip("#").strip().lower()
    return any(t.startswith(p) for p in KEEP_PREFIXES)


def _docstring_lines(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[int]:
    if not node.body:
        return set()
    first = node.body[0]
    if not isinstance(first, ast.Expr):
        return set()
    val = first.value
    if isinstance(val, ast.Constant) and isinstance(val.value, str):
        return set(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return set()


def _function_ranges(tree: ast.AST) -> list[tuple[int, int, set[int]]]:
    ranges: list[tuple[int, int, set[int]]] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.end_lineno:
            continue
        start = node.lineno + 1
        if node.decorator_list:
            start = node.decorator_list[-1].lineno + 1
        ranges.append((start, node.end_lineno, _docstring_lines(node)))
    return ranges


def strip_file(path: Path) -> bool:
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source)
    except SyntaxError:
        print(f"skip syntax error: {path}")
        return False

    lines = source.splitlines(keepends=True)
    remove: set[int] = set()
    for start, end, doc_lines in _function_ranges(tree):
        for lineno in range(start, end + 1):
            if lineno in doc_lines:
                continue
            idx = lineno - 1
            if idx < 0 or idx >= len(lines):
                continue
            line = lines[idx]
            stripped = line.strip()
            if not stripped.startswith("#"):
                continue
            if _keep_comment(stripped):
                continue
            remove.add(idx)

    func_lines: set[int] = set()
    for start, end, doc_lines in _function_ranges(tree):
        for lineno in range(start, end + 1):
            if lineno not in doc_lines:
                func_lines.add(lineno)

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except tokenize.TokenError:
        tokens = []

    trailing: dict[int, tuple[int, int]] = {}
    for tok in tokens:
        if tok.type != tokenize.COMMENT:
            continue
        if tok.start[0] not in func_lines:
            continue
        if _keep_comment(tok.string):
            continue
        line = lines[tok.start[0] - 1]
        if line.strip() == tok.string.strip():
            continue
        trailing[tok.start[0]] = (tok.start[1], tok.end[1])

    if trailing:
        for lineno, (col_start, _col_end) in trailing.items():
            idx = lineno - 1
            line = lines[idx]
            lines[idx] = line[: col_start - 1].rstrip() + ("\n" if line.endswith("\n") else "")

    if not remove and not trailing:
        return False

    new_lines = [ln for i, ln in enumerate(lines) if i not in remove]
    path.write_text("".join(new_lines), encoding="utf-8")
    return True


def main() -> int:
    changed = 0
    for path in sorted(ROOT.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if strip_file(path):
            print(path.relative_to(ROOT))
            changed += 1
    print(f"updated {changed} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
