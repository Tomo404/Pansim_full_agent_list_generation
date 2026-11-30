
from pathlib import Path
from collections import Counter
import csv

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / (
    "outputs/agent_attribute_generation/"
    "elderly_age_rebalancing/"
    "99b_agents_with_elderly_age_rebalanced.csv"
)

COLUMNS_TO_CHECK = [
    "workplace_assignment_type",
    "workplace_country",
    "domestic_worker_assignment_method",
    "old_worker_residence_county",
    "old_worker_sector_code",
    "old_worker_gender",
    "old_worker_age_group",
    "old_worker_education",
    "target_work_county",
    "final_work_county",
    "old_worker_used_fallback",
    "old_worker_fallback_level",
    "old_worker_used_teaor_fallback",
]

EXPECTED_AGENTS = 9_597_574

def main():
    counts = Counter()
    status_counts = Counter()
    total = 0

    if not INPUT.is_file():
        raise FileNotFoundError(INPUT)

    with INPUT.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)
        available = set(reader.fieldnames or [])

        missing = [
            c for c in COLUMNS_TO_CHECK
            if c not in available
        ]

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        for row in reader:
            total += 1
            status_counts[
                row["employment_layer_status"].strip()
            ] += 1

            for col in COLUMNS_TO_CHECK:
                if row[col].strip().casefold() == "na":
                    counts[col] += 1

            if total % 1_000_000 == 0:
                print(f"Checked {total:,} agents")

    print("\n" + "=" * 65)
    print("PANSIM - 21 PLACEHOLDER CHECK")
    print("=" * 65)
    print(f"Total agents: {total:,}")
    print(f"Expected agents: {EXPECTED_AGENTS:,}")
    print("Population count correct:",
          total == EXPECTED_AGENTS)

    print("\nEmployment statuses:")
    for status, n in sorted(status_counts.items()):
        print(f"  {status}: {n:,}")

    print("\nNA placeholders by column:")
    for col in COLUMNS_TO_CHECK:
        print(f"  {col}: {counts[col]:,}")

    print("\nTOTAL NA:", f"{sum(counts.values()):,}")

    if total != EXPECTED_AGENTS:
        print("\nWARNING: Population total mismatch!")
    elif sum(counts.values()) == 0:
        print("\nRESULT: Script 21 can be skipped.")
    else:
        print("\nRESULT: Targeted placeholder cleaning needed.")

    print("\nOriginal CSV unchanged.")


if __name__ == "__main__":
    main()
