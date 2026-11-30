
from pathlib import Path
from collections import Counter, defaultdict
import csv
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

OUT = ROOT / (
    "outputs/agent_attribute_generation/"
    "health_status_assignment"
)

AGENTS = ROOT / (
    "outputs/agent_attribute_generation/"
    "school_attendance_assignment/"
    "116_agents_with_school_attendance.csv"
)

HEALTH_LONG = OUT / "121_health_status_hier_long.csv"
SCALED_TARGETS = OUT / "137_generated_scaled_age_based_health_targets.csv"

REPORT = OUT / "149_health_dimension_preflight.csv"
SUMMARY = OUT / "150_health_dimension_preflight_summary.csv"

EXPECTED_POPULATION = 9_597_574
EXPECTED_HEALTH_POPULATION = 9_134_408

DIMENSION_COLUMNS = {
    "sex": "sex",
    "education": "education_level_calibrated",
    "economic_activity": "economic_activity_status_calibrated",
}

def age_group(age):
    if age < 5:
        return None
    if age <= 14:
        return "5–14 éves"
    if age <= 24:
        return "15–24 éves"
    if age <= 34:
        return "25–34 éves"
    if age <= 44:
        return "35–44 éves"
    if age <= 54:
        return "45–54 éves"
    if age <= 64:
        return "55–64 éves"
    if age <= 74:
        return "65–74 éves"
    if age <= 84:
        return "75–84 éves"
    return "85 éves és idősebb"

def normalize_county(value):
    value = value.strip()
    if value.endswith(" vármegye"):
        value = value[:-len(" vármegye")]
    return {
        "Gyor-Moson-Sopron": "Győr-Moson-Sopron",
        "Főváros": "Budapest",
        "Fováros": "Budapest",
    }.get(value, value)

def category_for_agent(row, dimension, age):
    if dimension == "sex":
        return {
            "male": "Férfi",
            "female": "Nő",
            "férfi": "Férfi",
            "nő": "Nő",
        }.get(row["sex"].strip().lower(), row["sex"].strip())

    if age < 15:
        return "15 évesnél fiatalabb személy"

    return row[DIMENSION_COLUMNS[dimension]].strip()

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    source = pd.read_csv(HEALTH_LONG, keep_default_na=False)
    targets = pd.read_csv(SCALED_TARGETS, keep_default_na=False)

    source_categories = defaultdict(set)

    for item in source.itertuples(index=False):
        source_categories[
            item.dimension_group
        ].add(item.dimension_category)

    agent_dimension_counts = Counter()
    age_cell_counts = Counter()
    status_counts = Counter()

    total = 0
    age_5plus = 0
    under_5 = 0

    with AGENTS.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)

        required = {
            "county_name",
            "settlement_type",
            "sex",
            "exact_age",
            "education_level_calibrated",
            "economic_activity_status_calibrated",
            "employment_layer_status",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(f"Missing agent columns: {missing}")

        for row in reader:
            total += 1
            age = int(row["exact_age"])

            status_counts[
                row["employment_layer_status"].strip()
            ] += 1

            if age < 5:
                under_5 += 1
                continue

            age_5plus += 1

            county = normalize_county(row["county_name"])
            settlement_type = row["settlement_type"].strip()
            group = age_group(age)

            age_cell_counts[
                (county, settlement_type, group)
            ] += 1

            for dimension in DIMENSION_COLUMNS:
                category = category_for_agent(
                    row, dimension, age
                )

                agent_dimension_counts[
                    (county, settlement_type, dimension, category)
                ] += 1

            if total % 1_000_000 == 0:
                print(f"Checked {total:,} agents")

    report_rows = []

    for key, count in sorted(agent_dimension_counts.items()):
        county, settlement_type, dimension, category = key

        in_source = category in source_categories[dimension]

        report_rows.append({
            "county_name": county,
            "settlement_type": settlement_type,
            "dimension_group": dimension,
            "dimension_category": category,
            "agent_count": count,
            "category_exists_in_source": in_source,
        })

    report = pd.DataFrame(report_rows)
    report.to_csv(
        REPORT, index=False, encoding="utf-8-sig"
    )

    # Compare every generated age cell with its
    # scaled target for each health question.
    target_totals = (
        targets.groupby(
            [
                "county_name",
                "settlement_type",
                "health_age_group",
                "health_question",
            ]
        )["target_count"].sum()
    )

    questions = sorted(targets["health_question"].unique())

    age_mismatches = 0

    for (county, stype, group), count in age_cell_counts.items():
        for question in questions:
            actual = int(target_totals.get(
                (county, stype, group, question), 0
            ))
            if actual != count:
                age_mismatches += 1

    unmapped = report.loc[
        ~report["category_exists_in_source"]
    ]

    print("\n" + "=" * 65)
    print("HEALTH MULTIDIMENSIONAL PREFLIGHT")
    print("=" * 65)

    print(f"Total agents: {total:,}")
    print(f"5+ agents: {age_5plus:,}")
    print(f"Under 5: {under_5:,}")
    print(f"Age cell target mismatches: {age_mismatches:,}")
    print(
        "Unmapped demographic categories:",
        len(unmapped)
    )

    print("\nEmployment status:")
    for key, count in sorted(status_counts.items()):
        print(f"  {key}: {count:,}")

    if not unmapped.empty:
        print("\nUnmapped categories:")
        print(
            unmapped.groupby(
                ["dimension_group", "dimension_category"]
            )["agent_count"].sum().to_string()
        )

    summary_rows = [
        ("total_agents", total),
        ("age_5plus_agents", age_5plus),
        ("under_5_agents", under_5),
        ("expected_population_match",
         total == EXPECTED_POPULATION),
        ("expected_5plus_match",
         age_5plus == EXPECTED_HEALTH_POPULATION),
        ("age_target_mismatches", age_mismatches),
        ("unmapped_dimension_cells", len(unmapped)),
    ]

    for status, count in sorted(status_counts.items()):
        summary_rows.append(
            (f"employment__{status}", count)
        )

    pd.DataFrame(
        summary_rows, columns=["metric", "value"]
    ).to_csv(
        SUMMARY, index=False, encoding="utf-8-sig"
    )

    print("\nReports:")
    print(REPORT)
    print(SUMMARY)

    if total != EXPECTED_POPULATION:
        raise ValueError("Population total mismatch")

    if age_5plus != EXPECTED_HEALTH_POPULATION:
        raise ValueError("5+ population mismatch")

    if age_mismatches:
        raise ValueError("Health age targets do not match agents")

    print("\nPreflight completed.")

if __name__ == "__main__":
    main()
