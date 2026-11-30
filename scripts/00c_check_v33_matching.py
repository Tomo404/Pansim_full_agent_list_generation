
from pathlib import Path
from collections import Counter
import csv
import re
import json

# ============================================================
# 00c - V3.3 MATCHING PREFLIGHT
# Read-only check before script 20
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

CURRENT = ROOT / (
    "outputs/agent_attribute_generation/"
    "foreign_workplace_assignment/"
    "95_agents_with_compact_foreign_domestic_workplace_status.csv"
)

V33 = ROOT / "data/raw_reference/agents_with_workplaces_v33.csv"

OUT = ROOT / "outputs/pipeline_audit/v33_preflight"

PENDING_STATUS = "EMP_DOM_PENDING"
FOREIGN_STATUS = "EMP_FOREIGN"
NOT_EMP_STATUS = "NOT_EMP"


def normalize(value):
    return re.sub(r"\s+", " ", str(value).strip())


def county(value):
    x = normalize(value)
    if x.lower().endswith(" vármegye"):
        x = x[:-9].strip()

    replacements = {
        "Főváros": "Budapest",
        "főváros": "Budapest",
        "Győr-Moson-Sopron": "Győr-Moson-Sopron",
        "Gyor-Moson-Sopron": "Győr-Moson-Sopron",
    }
    return replacements.get(x, x)


def sex(value):
    x = normalize(value).lower()
    return {
        "férfi": "male",
        "ferfi": "male",
        "male": "male",
        "nő": "female",
        "no": "female",
        "female": "female",
    }.get(x, x)


def age_group(age):
    a = int(float(age))

    if a < 15:
        return "15 évesnél fiatalabb"
    if a >= 70:
        return "70 éves és idősebb"

    lo = 15 if a < 20 else 20 + ((a - 20) // 5) * 5
    return f"{lo}–{lo + 4} éves"


def key_current(row):
    return (
        county(row["county_name"]),
        sex(row["sex"]),
        age_group(row["exact_age"]),
        normalize(row["education_level_calibrated"]),
    )


def key_v33(row):
    return (
        county(row["county"]),
        sex(row["gender"]),
        normalize(row["age_group"]).replace("-", "–"),
        normalize(row["education"]),
    )


def write_rows(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    current_keys = Counter()
    v33_keys = Counter()

    current_counties = Counter()
    v33_counties = Counter()
    statuses = Counter()

    missing_v33_workplace = 0
    v33_rows = 0

    print("=" * 65)
    print("PANSIM V3.3 MATCHING PREFLIGHT")
    print("=" * 65)

    if not CURRENT.is_file() or not V33.is_file():
        raise FileNotFoundError(
            f"Missing input: CURRENT={CURRENT.exists()}, "
            f"V33={V33.exists()}"
        )

    print("\n[1/3] Reading current 95 agents...")

    with CURRENT.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)

        required = {
            "employment_layer_status",
            "county_name", "sex", "exact_age",
            "education_level_calibrated",
        }
        assert required.issubset(reader.fieldnames), (
            f"Missing columns: {required - set(reader.fieldnames)}"
        )

        for n, row in enumerate(reader, 1):
            status = normalize(row["employment_layer_status"])
            statuses[status] += 1

            if status == PENDING_STATUS:
                key = key_current(row)
                current_keys[key] += 1
                current_counties[key[0]] += 1

            if n % 1_000_000 == 0:
                print(f"  Current: {n:,}")

    print("\n[2/3] Reading V3.3 worker records...")

    with V33.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)

        required = {
            "county", "gender", "age_group",
            "education", "workplace_id",
        }
        assert required.issubset(reader.fieldnames), (
            f"Missing columns: {required - set(reader.fieldnames)}"
        )

        for n, row in enumerate(reader, 1):
            key = key_v33(row)
            v33_keys[key] += 1
            v33_counties[key[0]] += 1
            v33_rows += 1

            if not normalize(row["workplace_id"]):
                missing_v33_workplace += 1

            if n % 1_000_000 == 0:
                print(f"  V3.3: {n:,}")

    print("\n[3/3] Comparing demographic keys...")

    all_keys = sorted(set(current_keys) | set(v33_keys))

    exact_matches = 0
    unmatched_current = 0
    surplus_v33 = 0

    key_rows = []

    for key in all_keys:
        current_n = current_keys[key]
        old_n = v33_keys[key]
        matched = min(current_n, old_n)

        deficit = max(0, current_n - old_n)
        surplus = max(0, old_n - current_n)

        exact_matches += matched
        unmatched_current += deficit
        surplus_v33 += surplus

        key_rows.append((
            *key,
            current_n, old_n, matched, deficit, surplus
        ))

    key_rows.sort(key=lambda x: x[-2], reverse=True)

    write_rows(
        OUT / "01_demographic_key_matching.csv",
        [
            "county", "sex", "age_group", "education",
            "current_95", "v33", "exact_match",
            "current_deficit", "v33_surplus",
        ],
        key_rows
    )

    county_rows = []

    for name in sorted(set(current_counties) | set(v33_counties)):
        a = current_counties[name]
        b = v33_counties[name]
        county_rows.append((name, a, b, a - b))

    write_rows(
        OUT / "02_county_comparison.csv",
        ["county", "current_domestic", "v33", "difference"],
        county_rows
    )

    current_domestic = sum(current_keys.values())

    result = {
        "status_counts": dict(statuses),
        "total_current_agents": sum(statuses.values()),
        "current_domestic_pending": current_domestic,
        "current_foreign": statuses[FOREIGN_STATUS],
        "current_not_employed": statuses[NOT_EMP_STATUS],
        "v33_worker_records": v33_rows,
        "v33_missing_workplace_id": missing_v33_workplace,
        "exact_demographic_matches": exact_matches,
        "current_without_exact_match": unmatched_current,
        "v33_surplus_after_matching": surplus_v33,
        "exact_match_percentage": round(
            100 * exact_matches / current_domestic, 4
        ) if current_domestic else 0,
        "unique_current_keys": len(current_keys),
        "unique_v33_keys": len(v33_keys),
        "important_note": (
            "Counts use county/sex/age/education keys only. "
            "They do not guarantee valid workplace capacity "
            "or preserved commuting flows."
        ),
    }

    with (OUT / "00_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 65)
    print("RESULTS")
    print("=" * 65)
    for k, v in result.items():
        print(f"{k}: {v}")

    print("\nOutput:", OUT)
    print("No original data files were modified.")


if __name__ == "__main__":
    main()
