
from pathlib import Path
from collections import Counter
import csv
import json
import re

# ============================================================
# 19b - PANSIM EMPLOYMENT REALISM VALIDATION
#
# Input: 99_agents_with_domestic_workplaces.csv
#
# Read-only:
# - Age and employment consistency
# - Young and elderly employed agents
# - Explicit pensioner status, when available
# - Workplace consistency
# - County-level statistics
# - Nationwide totals
#
# Does NOT modify agent data.
# Does NOT load the complete CSV into memory.
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / (
    "outputs/agent_attribute_generation/"
    "domestic_workplace_assignment/"
    "99_agents_with_domestic_workplaces.csv"
)

OUT = ROOT / (
    "outputs/agent_attribute_generation/"
    "employment_realism_validation"
)

PROGRESS_EVERY = 1_000_000

EXPECTED = {
    "total": 9_597_574,
    "EMP_DOM": 4_594_974,
    "EMP_FOREIGN": 122_581,
    "NOT_EMP": 4_880_019,
}

EMPLOYED = {"EMP_DOM", "EMP_FOREIGN"}

INVALID_WORKPLACE_IDS = {
    "", "no_work", "napp", "na", "n/a",
    "none", "nan", "null", "missing"
}

ACTIVITY_COLUMN_CANDIDATES = [
    "economic_activity_status",
    "economic_activity_status_calibrated",
    "economic_activity_calibrated",
    "economic_activity",
    "activity_status",
    "economic_status",
    "labour_market_status",
    "labor_market_status",
]

RETIREMENT_TERMS = (
    "nyugdíjas", "nyugdijas",
    "retired", "pensioner", "pensioned"
)


def clean(value):
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


def parse_age(value):
    value = clean(value)
    if not value:
        return None
    try:
        age = float(value)
        if not age.is_integer():
            return None
        age = int(age)
        return age if 0 <= age <= 120 else None
    except (ValueError, OverflowError):
        return None


def age_band(age):
    if age is None:
        return "UNKNOWN"
    if age < 15:
        return "00-14"
    if age < 18:
        return "15-17"
    if age < 25:
        return "18-24"
    if age < 35:
        return "25-34"
    if age < 45:
        return "35-44"
    if age < 55:
        return "45-54"
    if age < 65:
        return "55-64"
    if age < 70:
        return "65-69"
    if age < 75:
        return "70-74"
    if age < 80:
        return "75-79"
    return "80+"


def is_retired(value):
    value = clean(value).casefold()
    return any(term in value for term in RETIREMENT_TERMS)


def save_rows(filename, header, rows):
    path = OUT / filename
    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def save_counter(filename, labels, counter):
    rows = []
    for key, count in sorted(
        counter.items(), key=lambda item: str(item[0])
    ):
        if not isinstance(key, tuple):
            key = (key,)
        rows.append((*key, count))

    save_rows(filename, [*labels, "agents"], rows)


def main():
    if not INPUT.is_file():
        raise FileNotFoundError(
            f"99-es ágenslista nem található:\n{INPUT}"
        )

    OUT.mkdir(parents=True, exist_ok=True)

    statuses = Counter()
    age_status = Counter()
    county_status = Counter()
    county_flags = Counter()
    flags = Counter()
    activity_values = Counter()
    activity_employed = Counter()
    retired_age = Counter()

    total = 0
    employed_total = 0
    valid_age_total = 0

    # Separate census-style age summary.
    age_groups = Counter()

    print("=" * 65)
    print("PANSIM - EMPLOYMENT REALISM VALIDATION")
    print("=" * 65)
    print("Input:", INPUT)

    with INPUT.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)

        columns = reader.fieldnames or []

        required = {
            "employment_layer_status",
            "exact_age",
            "county_name",
            "workplace_id",
        }

        missing = required - set(columns)

        if missing:
            raise ValueError(
                f"Hiányzó kötelező oszlopok: {sorted(missing)}"
            )

        activity_col = next(
            (c for c in ACTIVITY_COLUMN_CANDIDATES
             if c in columns),
            None
        )

        print("\nDetected columns:")
        print("  Age: exact_age")
        print("  Employment: employment_layer_status")
        print("  Residence county: county_name")
        print("  Workplace ID: workplace_id")
        print("  Economic activity:", activity_col)

        if activity_col is None:
            print(
                "\nWARNING: No separate economic activity "
                "column recognized. Retirement checks "
                "will be marked as unavailable."
            )

        for row in reader:
            total += 1

            status = clean(
                row["employment_layer_status"]
            )
            age = parse_age(row["exact_age"])
            county = clean(row["county_name"]) or "UNKNOWN"
            workplace_id = clean(row["workplace_id"])

            country = clean(
                row.get("workplace_country", "")
            ).upper()

            activity = (
                clean(row.get(activity_col, ""))
                if activity_col else ""
            )

            employed = status in EMPLOYED
            band = age_band(age)

            statuses[status] += 1
            age_status[(band, status)] += 1
            county_status[(county, status)] += 1

            if age is not None:
                valid_age_total += 1
                age_groups[band] += 1
            else:
                flags["INVALID_OR_MISSING_AGE"] += 1
                county_flags[
                    (county, "INVALID_OR_MISSING_AGE")
                ] += 1

            if employed:
                employed_total += 1

                if age is not None:
                    if age < 15:
                        flags["EMPLOYED_UNDER_15"] += 1
                        county_flags[
                            (county, "EMPLOYED_UNDER_15")
                        ] += 1

                    if 15 <= age <= 17:
                        flags["EMPLOYED_15_17"] += 1
                        county_flags[
                            (county, "EMPLOYED_15_17")
                        ] += 1

                    if age >= 65:
                        flags["EMPLOYED_65_PLUS"] += 1
                        county_flags[
                            (county, "EMPLOYED_65_PLUS")
                        ] += 1

                    if age >= 80:
                        flags["EMPLOYED_80_PLUS"] += 1
                        county_flags[
                            (county, "EMPLOYED_80_PLUS")
                        ] += 1

            if status == "EMP_DOM":
                if (
                    workplace_id.casefold()
                    in INVALID_WORKPLACE_IDS
                ):
                    flags["DOMESTIC_MISSING_WORKPLACE"] += 1
                    county_flags[
                        (county, "DOMESTIC_MISSING_WORKPLACE")
                    ] += 1

                if country and country != "HU":
                    flags["DOMESTIC_NON_HU_COUNTRY"] += 1

            elif status == "EMP_FOREIGN":
                if country == "HU":
                    flags["FOREIGN_HU_COUNTRY"] += 1

            elif status == "NOT_EMP":
                if (
                    workplace_id.casefold()
                    not in INVALID_WORKPLACE_IDS
                ):
                    flags["NOT_EMP_WITH_WORKPLACE_ID"] += 1
                    county_flags[
                        (county, "NOT_EMP_WITH_WORKPLACE_ID")
                    ] += 1

            else:
                flags["UNKNOWN_EMPLOYMENT_STATUS"] += 1

            # Retirement is determined only from explicit
            # activity information, never from age alone.
            if activity_col:
                activity_values[activity] += 1
                if employed:
                    activity_employed[activity] += 1

                if is_retired(activity):
                    flags["EXPLICIT_RETIRED_TOTAL"] += 1
                    retired_age[(band, status)] += 1

                    if employed:
                        flags["RETIRED_AND_EMPLOYED_REVIEW"] += 1
                        county_flags[
                            (county, "RETIRED_AND_EMPLOYED_REVIEW")
                        ] += 1

            if total % PROGRESS_EVERY == 0:
                print(f"Processed {total:,} agents")

    # ========================================================
    # OUTPUTS
    # ========================================================

    save_counter(
        "01_age_employment.csv",
        ["age_band", "employment_status"],
        age_status
    )

    save_counter(
        "02_county_employment.csv",
        ["county", "employment_status"],
        county_status
    )

    save_counter(
        "03_county_warning_flags.csv",
        ["county", "warning_type"],
        county_flags
    )

    save_counter(
        "04_economic_activity_values.csv",
        ["economic_activity"],
        activity_values
    )

    save_counter(
        "05_employed_by_activity.csv",
        ["economic_activity"],
        activity_employed
    )

    save_counter(
        "06_explicit_retired_by_age.csv",
        ["age_band", "employment_status"],
        retired_age
    )

    expected_employed = (
        EXPECTED["EMP_DOM"] + EXPECTED["EMP_FOREIGN"]
    )

    checks = {
        "total_agents": total,
        "expected_agents": EXPECTED["total"],
        "total_agents_match": total == EXPECTED["total"],
        "domestic_employed": statuses["EMP_DOM"],
        "foreign_employed": statuses["EMP_FOREIGN"],
        "not_employed": statuses["NOT_EMP"],
        "total_employed": employed_total,
        "expected_employed": expected_employed,
        "valid_age_records": valid_age_total,
        "activity_column_detected": activity_col,
        "age_employment_flags": dict(flags),
        "status_counts": dict(statuses),
        "age_distribution": dict(age_groups),
        "status_targets_match": all(
            statuses[k] == v
            for k, v in EXPECTED.items()
            if k != "total"
        ),
        "retirement_check_available": activity_col is not None,
        "note": (
            "Age-based employment flags indicate cases "
            "requiring review, not necessarily invalid "
            "agents. Retirement is never inferred "
            "from age alone."
        ),
    }

    with (
        OUT / "00_employment_realism_summary.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            checks, f, indent=2, ensure_ascii=False
        )

    save_rows(
        "07_validation_metrics.csv",
        ["metric", "value"],
        [
            ("total_agents", total),
            ("total_employed", employed_total),
            ("domestic_employed", statuses["EMP_DOM"]),
            ("foreign_employed", statuses["EMP_FOREIGN"]),
            ("not_employed", statuses["NOT_EMP"]),
            ("valid_age_records", valid_age_total),
            ("total_agents_match", total == EXPECTED["total"]),
            (
                "status_targets_match",
                checks["status_targets_match"]
            ),
            *sorted(flags.items()),
        ]
    )

    print("\n" + "=" * 65)
    print("NATIONWIDE RESULTS")
    print("=" * 65)

    print(f"All agents: {total:,}")
    print(f"Domestic employed: {statuses['EMP_DOM']:,}")
    print(f"Foreign employed: {statuses['EMP_FOREIGN']:,}")
    print(f"Not employed: {statuses['NOT_EMP']:,}")
    print(f"Total employed: {employed_total:,}")

    print("\nReview flags:")
    for name, value in sorted(flags.items()):
        print(f"  {name}: {value:,}")

    print("\nPopulation targets match:",
          checks["status_targets_match"])

    print("Reports saved to:", OUT)
    print("Original agent file unchanged.")


if __name__ == "__main__":
    main()
