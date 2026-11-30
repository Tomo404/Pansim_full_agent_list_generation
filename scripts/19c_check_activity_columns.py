
from pathlib import Path
from collections import Counter
import csv
import json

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

def age_band(value):
    try:
        age = int(float(value))
    except (ValueError, TypeError):
        return "UNKNOWN"

    if age < 15:
        return "00-14"
    if age < 18:
        return "15-17"
    if age < 25:
        return "18-24"
    if age < 65:
        return "25-64"
    if age < 80:
        return "65-79"
    return "80+"


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    with INPUT.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []

        activity_columns = [
            c for c in columns
            if any(word in c.lower() for word in (
                "activity", "employment", "retir",
                "pension", "economic"
            ))
        ]

        print("Activity-related columns:")
        for c in activity_columns:
            print(" ", c)

        if "employment_layer_status" not in columns:
            raise ValueError("Missing employment_layer_status")

        counts = Counter()
        combinations = Counter()
        by_age = Counter()
        total = 0

        for row in reader:
            total += 1

            status = row["employment_layer_status"].strip()
            band = age_band(row.get("exact_age", ""))

            for col in activity_columns:
                value = row.get(col, "").strip()

                counts[(col, value)] += 1
                combinations[(col, value, status)] += 1
                by_age[(col, value, status, band)] += 1

            if total % 1_000_000 == 0:
                print(f"Processed {total:,} agents")

    def write(name, header, counter):
        with (OUT / name).open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.writer(f)
            writer.writerow(header)

            for key, n in sorted(counter.items()):
                writer.writerow([*key, n])

    write(
        "08_activity_column_values.csv",
        ["column", "value", "agents"],
        counts
    )

    write(
        "09_activity_vs_employment.csv",
        ["column", "value", "employment_status", "agents"],
        combinations
    )

    write(
        "10_activity_age_employment.csv",
        [
            "column", "value", "employment_status",
            "age_band", "agents"
        ],
        by_age
    )

    with (OUT / "11_activity_columns.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            {
                "total_agents": total,
                "activity_related_columns": activity_columns
            },
            f, ensure_ascii=False, indent=2
        )

    print("\nCompleted.")
    print("Agents:", total)
    print("Reports:", OUT)


if __name__ == "__main__":
    main()
