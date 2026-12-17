#!/usr/bin/env python3
"""Deterministic verification gate for CSTR RL Final Project micro-steps in T3 Code.

Runs fast, repeatable checks before closing any micro-step:
1. All Python files in `src/` and `scripts/` compile without syntax errors.
2. AST check: NO `stable_baselines3` or `sb3_contrib` imports inside `src/`.
3. All YAML files in `configs/` parse cleanly via `yaml.safe_load`.
4. Any `.ipynb` in `notebooks/` is valid JSON with 0 error outputs.
5. Saved models in `results/models/` stay strictly under 50 MB total.
6. Exported figures in `results/figures/` are non-empty (> 0 bytes).
7. Core deliverable files (`README.md`, `requirements.txt`, `report/memoria.pdf`) exist.
"""

from __future__ import annotations

import ast
import json
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_IMPORTS = {"stable_baselines3", "sb3_contrib"}
MAX_MODELS_MB = 50.0


def check_forbidden_imports(py_file: Path) -> list[str]:
    found: list[str] = []
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_file))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg in FORBIDDEN_IMPORTS:
                    found.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_pkg = node.module.split(".")[0]
            if root_pkg in FORBIDDEN_IMPORTS:
                found.append(node.module)
    return found


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    # 1 & 2. Compile Python files in src/ and scripts/ + check forbidden SB3 imports in src/
    src_dir = ROOT / "src"
    scripts_dir = ROOT / "scripts"
    src_py = sorted(src_dir.rglob("*.py")) if src_dir.is_dir() else []
    script_py = sorted(scripts_dir.rglob("*.py")) if scripts_dir.is_dir() else []

    for py_file in src_py + script_py:
        try:
            py_compile.compile(str(py_file), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"Error de sintaxis en {py_file.relative_to(ROOT)}: {exc}")
            continue

        if py_file in src_py:
            bad_imports = check_forbidden_imports(py_file)
            for mod in bad_imports:
                errors.append(
                    f"Importación prohibida en {py_file.relative_to(ROOT)}: `{mod}` "
                    "(la rúbrica prohíbe Stable-Baselines3 en los métodos principales)."
                )

    # 3. Validate YAML files in configs/
    cfg_dir = ROOT / "configs"
    yaml_files = (
        sorted(list(cfg_dir.glob("*.yaml")) + list(cfg_dir.glob("*.yml")))
        if cfg_dir.is_dir()
        else []
    )
    if yaml_files:
        try:
            import yaml  # type: ignore

            for yf in yaml_files:
                data = yaml.safe_load(yf.read_text(encoding="utf-8"))
                if data is None:
                    warnings.append(f"Configuración YAML vacía: {yf.relative_to(ROOT)}")
        except ImportError:
            warnings.append("`pyyaml` no disponible en este intérprete; usa `.venv/bin/python`.")
        except Exception as exc:
            errors.append(f"YAML inválido en configs/: {exc}")

    # 4. Validate notebooks (.ipynb) if any exist
    nb_dir = ROOT / "notebooks"
    nb_files = sorted(nb_dir.glob("*.ipynb")) if nb_dir.is_dir() else []
    for nb_file in nb_files:
        try:
            nb = json.loads(nb_file.read_text(encoding="utf-8"))
            for idx, cell in enumerate(nb.get("cells", [])):
                for out in cell.get("outputs", []):
                    if out.get("output_type") == "error":
                        errors.append(
                            f"Celda {idx} con error en {nb_file.name}: "
                            f"{out.get('ename', 'Error')}: {out.get('evalue', '')}"
                        )
        except Exception as exc:
            errors.append(f"Notebook inválido {nb_file.relative_to(ROOT)}: {exc}")

    # 5. Check total size of saved models (< 50 MB)
    models_dir = ROOT / "results" / "models"
    model_files = (
        [p for p in sorted(models_dir.rglob("*")) if p.is_file() and not p.name.startswith(".")]
        if models_dir.is_dir()
        else []
    )
    total_models_mb = sum(p.stat().st_size for p in model_files) / (1024 * 1024)
    if total_models_mb > MAX_MODELS_MB:
        errors.append(
            f"Los modelos en `results/models/` pesan {total_models_mb:.2f} MB "
            f"(máximo permitido por rúbrica: {MAX_MODELS_MB:.0f} MB)."
        )

    # 6. Check non-empty figures
    fig_dir = ROOT / "results" / "figures"
    fig_files = (
        [p for p in sorted(fig_dir.rglob("*")) if p.is_file() and not p.name.startswith(".")]
        if fig_dir.is_dir()
        else []
    )
    for fig in fig_files:
        if fig.stat().st_size == 0:
            errors.append(f"Figura vacía (0 B): {fig.relative_to(ROOT)}")

    # 7. Check core deliverable files
    for deliverable in ("README.md", "requirements.txt", "report/memoria.pdf"):
        if not (ROOT / deliverable).is_file():
            errors.append(f"Falta archivo entregable obligatorio: `{deliverable}`")

    print("=== VERIFY STEP — CSTR RL (pc-gym) ===")
    print(
        f"- Python src/: {len(src_py)} | YAML configs/: {len(yaml_files)} | "
        f"Figuras: {len(fig_files)} | Modelos: {len(model_files)} ({total_models_mb:.2f} MB)"
    )
    for w in warnings:
        print(f"[AVISO] {w}")
    if errors:
        for e in errors:
            print(f"[ERROR] {e}")
        return 1

    print("[OK] Todas las comprobaciones deterministas de la rúbrica pasaron sin errores.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
