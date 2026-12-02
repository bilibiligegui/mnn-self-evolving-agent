from __future__ import annotations

import ast
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
TEACHING_DIRS = [PROJECT / "geothink_phase1", PROJECT / "geothink_tutor.py"]


def _iter_py_files():
    for item in TEACHING_DIRS:
        if item.is_file():
            yield item
        else:
            yield from item.rglob("*.py")


def test_teaching_path_does_not_import_or_call_ollama():
    hits = []
    for path in _iter_py_files():
        if path.name.endswith(".pyc") or "__pycache__" in str(path):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "ollama" in alias.name.lower():
                        hits.append(f"{path.relative_to(PROJECT)}:import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module and "ollama" in node.module.lower():
                hits.append(f"{path.relative_to(PROJECT)}:from {node.module}")
            elif isinstance(node, ast.Attribute) and getattr(node, "attr", "") == "ollama":
                hits.append(f"{path.relative_to(PROJECT)}:attr ollama")
    assert hits == []
