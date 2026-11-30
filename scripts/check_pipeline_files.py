
from pathlib import Path
from datetime import datetime
import os
import re

# Automatikusan felismeri, hogy a script a
# projekt főmappájában vagy a scripts mappában van-e.
ROOT = Path(__file__).resolve().parent

if ROOT.name.lower() == "scripts":
    ROOT = ROOT.parent

EXCLUDED = {
    ".venv", ".idea", ".git",
    "__pycache__", "node_modules"
}

CHECKPOINTS = [
    "05_flat_combined",
    "05_generated_households",
    "18_generated_agents",
    "29_generated_agents",
    "43_generated_agents",
    "55_agents",
    "64_agents",
    "84_foreign",
    "90_agents",
    "95_agents",
    "99_agents",
    "116_agents",
    "121_health",
    "127_age",
    "130_agents",
    "137_generated",
    "144_agents",
]

REFERENCE_FILES = [
    "telepules_hierarchia.xlsx",
    "agents_with_workplaces.csv",
    "agents_with_workplaces_v33.csv",
]

def readable_size(size):
    if size >= 1024 ** 3:
        return f"{size / 1024 ** 3:.2f} GB"
    if size >= 1024 ** 2:
        return f"{size / 1024 ** 2:.1f} MB"
    return f"{size / 1024:.1f} KB"

files = []

# Csak a fájlok neveit, méretét és útvonalát olvassuk.
# A 9 GB-os CSV tartalmát NEM nyitjuk meg.
for folder, subdirs, filenames in os.walk(ROOT):
    subdirs[:] = [
        d for d in subdirs
        if d not in EXCLUDED
    ]

    for filename in filenames:
        path = Path(folder) / filename

        # ZIP-eket és egyéb projektarchívumokat kihagyjuk.
        if path.suffix.lower() in {".zip", ".7z", ".rar"}:
            continue

        files.append(path)

lines = []

def add(text=""):
    lines.append(str(text))

def describe(path):
    info = path.stat()
    modified = datetime.fromtimestamp(
        info.st_mtime
    ).strftime("%Y-%m-%d")

    return (
        f"{path.relative_to(ROOT)}"
        f" | {readable_size(info.st_size)}"
        f" | {modified}"
    )

add(f"PROJECT: {ROOT}")
add(f"FILES FOUND: {len(files)}")
add("=" * 90)

add("\n1. FONTOS PIPELINE CHECKPOINTOK")
add("-" * 90)

for prefix in CHECKPOINTS:
    matches = [
        p for p in files
        if p.name.lower().startswith(prefix.lower())
    ]

    add(f"\n{prefix}: {len(matches)} találat")

    if matches:
        for path in sorted(matches):
            add("  [MEGVAN] " + describe(path))
    else:
        add("  [HIÁNYZIK]")

add("\n2. FONTOS REFERENCIAÁLLOMÁNYOK")
add("-" * 90)

for name in REFERENCE_FILES:
    matches = [
        p for p in files
        if p.name.lower() == name.lower()
    ]

    add(f"\n{name}: {len(matches)} találat")

    for path in sorted(matches):
        add("  " + describe(path))

add("\n3. PYTHON SZKRIPTEK")
add("-" * 90)

scripts = [
    p for p in files
    if p.suffix.lower() == ".py"
]

def script_sort_key(path):
    match = re.match(r"^(\d+)", path.name)
    number = int(match.group(1)) if match else 9999
    return number, path.name.lower()

for path in sorted(scripts, key=script_sort_key):
    add(describe(path))

add("\n4. ADATMAPPAK")
add("-" * 90)

for folder_name in ("data", "outputs"):
    folder = ROOT / folder_name

    matches = [
        p for p in files
        if folder in p.parents
    ]

    add(f"{folder_name}: {len(matches)} fájl")

    extensions = {}

    for path in matches:
        ext = path.suffix.lower()
        extensions[ext] = extensions.get(ext, 0) + 1

    add(f"  Kiterjesztések: {extensions}")

report = ROOT / "pipeline_inventory.txt"
report.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

print("\n".join(lines))
print("\nRiport mentve:", report)
