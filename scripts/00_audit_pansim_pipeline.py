
from pathlib import Path
from collections import defaultdict
import ast
import csv
import re
import os
import json

# ============================================================
# 00 - PANSIM PIPELINE AUDIT
# READ-ONLY PROJECT INVENTORY AND STATIC DEPENDENCY ANALYSIS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
REPORT_DIR = ROOT / "outputs" / "pipeline_audit"

SKIP_DIRS = {
    ".venv", "venv", ".git", "__pycache__", ".idea",
    "node_modules", "pipeline_audit"
}

DATA_EXTENSIONS = {
    ".csv", ".tsv", ".xlsx", ".xls", ".xlsm",
    ".parquet", ".npy", ".npz", ".json",
    ".pkl", ".pickle", ".zip", ".sqlite", ".db"
}

# A nevükben szereplő kiterjesztés alapján megfogható
# fájlhivatkozások, akár összefűzött stringekben is.
FILE_RE = re.compile(
    r"""[\w.\-]+?\.(?:csv|tsv|xlsx|xls|xlsm|parquet|
    npy|npz|json|pkl|pickle|zip|sqlite|db)""",
    re.IGNORECASE | re.VERBOSE
)

def relative(path):
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def save_csv(name, rows, columns):
    path = REPORT_DIR / name
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=columns, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def walk_project():
    for current, dirs, files in os.walk(ROOT):
        dirs[:] = [
            d for d in dirs
            if d not in SKIP_DIRS
        ]
        for filename in files:
            yield Path(current) / filename


def read_header(path):
    """Only read the first CSV/TSV record, never the full table."""
    if path.suffix.lower() not in {".csv", ".tsv"}:
        return ""

    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","

    for encoding in ("utf-8-sig", "cp1250", "latin-1"):
        try:
            with path.open(
                "r", encoding=encoding, newline=""
            ) as f:
                header = next(
                    csv.reader(f, delimiter=delimiter), []
                )
                return " | ".join(header[:150])
        except (UnicodeError, csv.Error):
            continue
        except (OSError, StopIteration):
            return ""

    return "HEADER_READ_ERROR"


def inventory_files(paths):
    rows = []
    for path in paths:
        if path.suffix.lower() not in DATA_EXTENSIONS:
            continue

        try:
            size = path.stat().st_size
        except OSError:
            continue

        rows.append({
            "file": path.name,
            "relative_path": relative(path),
            "extension": path.suffix.lower(),
            "size_gib": round(size / (1024 ** 3), 4),
            "size_mib": round(size / (1024 ** 2), 2),
            "columns_csv_tsv": read_header(path),
        })

    return sorted(
        rows, key=lambda x: x["size_gib"], reverse=True
    )


def analyze_script(path):
    source = path.read_text(
        encoding="utf-8-sig", errors="replace"
    )
    lines = source.splitlines()

    try:
        tree = ast.parse(source)
        syntax = "OK"
    except SyntaxError as error:
        tree = None
        syntax = f"SyntaxError line {error.lineno}"

    imports = set()
    functions = []
    references = []
    path_expressions = []

    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(
                    alias.name for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module)
            elif isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                functions.append(node.name)

            elif isinstance(
                node, (ast.Assign, ast.AnnAssign)
            ):
                try:
                    expression = ast.unparse(node)
                except Exception:
                    continue

                if any(token in expression.lower() for token in (
                    "path(", "_csv", "_xlsx", "_npy",
                    "input_", "output_", "read_csv",
                    "to_csv", "read_excel", "save("
                )):
                    path_expressions.append(
                        (node.lineno, expression[:600])
                    )

    # Capture both literals and commonly used path statements.
    for lineno, line in enumerate(lines, 1):
        matches = set(FILE_RE.findall(line))
        for filename in sorted(matches):
            lower_line = line.lower()

            if any(token in lower_line for token in (
                "to_csv", "to_excel", "write",
                "save", "output", "export"
            )):
                hint = "possible_output"
            elif any(token in lower_line for token in (
                "read_csv", "read_excel", "load",
                "input", "source"
            )):
                hint = "possible_input"
            else:
                hint = "unknown"

            references.append({
                "script": path.name,
                "line": lineno,
                "filename": filename,
                "direction_hint": hint,
                "source_line": line.strip()[:500],
            })

    return {
        "script": path.name,
        "relative_path": relative(path),
        "lines": len(lines),
        "syntax": syntax,
        "imports": ", ".join(sorted(imports)),
        "functions": ", ".join(sorted(set(functions))),
        "references": references,
        "path_expressions": path_expressions,
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PANSIM PROJECT AUDIT")
    print("Root:", ROOT)
    print("=" * 70)

    all_paths = list(walk_project())
    print("Project files discovered:", len(all_paths))

    # --------------------------------------------------------
    # 1. DATA INVENTORY
    # --------------------------------------------------------
    print("\n[1/4] Data file inventory...")

    inventory = inventory_files(all_paths)

    save_csv(
        "01_file_inventory.csv",
        inventory,
        [
            "file", "relative_path", "extension",
            "size_gib", "size_mib", "columns_csv_tsv"
        ],
    )

    # --------------------------------------------------------
    # 2. PYTHON SCRIPT INVENTORY
    # --------------------------------------------------------
    print("[2/4] Python script analysis...")

    script_paths = sorted(
        p for p in all_paths
        if p.suffix.lower() == ".py"
        and SCRIPTS_DIR in p.parents
    )

    analyses = [analyze_script(p) for p in script_paths]

    script_rows = []
    reference_rows = []
    expression_rows = []

    for analysis in analyses:
        script_rows.append({
            k: analysis[k]
            for k in (
                "script", "relative_path", "lines",
                "syntax", "imports", "functions"
            )
        })

        reference_rows.extend(analysis["references"])

        for line, expression in analysis["path_expressions"]:
            expression_rows.append({
                "script": analysis["script"],
                "line": line,
                "expression": expression,
            })

    save_csv(
        "02_script_inventory.csv",
        script_rows,
        [
            "script", "relative_path", "lines",
            "syntax", "imports", "functions"
        ],
    )

    save_csv(
        "03_script_file_references.csv",
        reference_rows,
        [
            "script", "line", "filename",
            "direction_hint", "source_line"
        ],
    )

    save_csv(
        "04_path_configurations.csv",
        expression_rows,
        ["script", "line", "expression"],
    )

    # --------------------------------------------------------
    # 3. FILE REFERENCE CROSS-CHECK
    # --------------------------------------------------------
    print("[3/4] Matching references to existing files...")

    existing_by_name = defaultdict(list)
    for row in inventory:
        existing_by_name[row["file"].lower()].append(
            row["relative_path"]
        )

    dependency_rows = []

    for ref in reference_rows:
        matches = existing_by_name.get(
            ref["filename"].lower(), []
        )

        dependency_rows.append({
            **ref,
            "file_exists_by_name": bool(matches),
            "matching_paths": " | ".join(matches),
            "match_count": len(matches),
        })

    save_csv(
        "05_dependency_candidates.csv",
        dependency_rows,
        [
            "script", "line", "filename",
            "direction_hint", "file_exists_by_name",
            "matching_paths", "match_count", "source_line"
        ],
    )

    # --------------------------------------------------------
    # 4. SUMMARY
    # --------------------------------------------------------
    print("[4/4] Generating summary...")

    total_size = sum(
        row["size_gib"] for row in inventory
    )

    summary = {
        "root": str(ROOT),
        "total_project_files_scanned": len(all_paths),
        "data_files": len(inventory),
        "python_scripts": len(analyses),
        "data_size_gib_approx": round(total_size, 3),
        "large_files": [
            {
                "path": r["relative_path"],
                "size_gib": r["size_gib"]
            }
            for r in inventory
            if r["size_gib"] >= 0.5
        ],
        "script_reference_count": len(reference_rows),
        "unmatched_reference_candidates": sum(
            not r["file_exists_by_name"]
            for r in dependency_rows
        )
    }

    with (REPORT_DIR / "06_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            summary, f, ensure_ascii=False, indent=2
        )

    print("\n" + "=" * 70)
    print("AUDIT FINISHED")
    print("=" * 70)
    print("Python scripts:", len(analyses))
    print("Data files:", len(inventory))
    print("Data size (GiB):", round(total_size, 2))
    print("Reference candidates:", len(reference_rows))
    print("\nLargest files:")

    for row in inventory[:15]:
        print(
            f"{row['size_gib']:8.3f} GiB  "
            f"{row['relative_path']}"
        )

    print("\nReports saved to:")
    print(REPORT_DIR)
    print("\nNo existing source/data files were modified.")


if __name__ == "__main__":
    main()
