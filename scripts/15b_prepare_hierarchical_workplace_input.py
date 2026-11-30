
from pathlib import Path
from collections import Counter
import csv

ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / (
    "outputs/agent_attribute_generation/"
    "55_agents_with_activity_education.csv"
)

OUTPUT = ROOT / (
    "outputs/agent_attribute_generation/"
    "64_agents_hierarchical_workplace_ready.csv"
)

EXPECTED_AGENTS = 9_597_574
EXPECTED_EMPLOYED = 4_717_555


def choose_column(fields, candidates):
    for name in candidates:
        if name in fields:
            return name
    raise ValueError(
        f"Nem találtam megfelelő oszlopot. "
        f"Elérhető oszlopok: {fields}"
    )


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    if OUTPUT.exists():
        raise FileExistsError(
            f"A kimenet már létezik: {OUTPUT}"
        )

    temporary = OUTPUT.with_suffix(".csv.tmp")
    counts = Counter()

    try:
        with SOURCE.open(
            "r", encoding="utf-8-sig", newline=""
        ) as src, temporary.open(
            "w", encoding="utf-8-sig", newline=""
        ) as dst:

            reader = csv.DictReader(src)
            fields = list(reader.fieldnames or [])

            activity_col = choose_column(fields, [
                "economic_activity_status_assigned",
                "economic_activity_status_hier_assigned",
                "economic_activity_status_final",
                "economic_activity_status_calibrated",
                "economic_activity_status",
            ])

            education_col = choose_column(fields, [
                "education_level_assigned",
                "education_level_hier_assigned",
                "education_level_calibrated",
                "education_level",
            ])

            print("Aktivitási oszlop:", activity_col)
            print("Végzettségi oszlop:", education_col)

            extra = [
                "economic_activity_status_calibrated",
                "education_level_calibrated",
            ]

            output_fields = fields + [
                col for col in extra if col not in fields
            ]

            writer = csv.DictWriter(
                dst, fieldnames=output_fields
            )
            writer.writeheader()

            for row in reader:
                activity = row[activity_col]
                education = row[education_col]

                row[
                    "economic_activity_status_calibrated"
                ] = activity

                row[
                    "education_level_calibrated"
                ] = education

                writer.writerow(row)

                counts["agents"] += 1

                if activity == "Foglalkoztatott":
                    counts["employed"] += 1

                if counts["agents"] % 1_000_000 == 0:
                    print(
                        f"Feldolgozva: "
                        f"{counts['agents']:,}"
                    )

        if counts["agents"] != EXPECTED_AGENTS:
            raise AssertionError(
                f"Ágenslétszám: {counts['agents']}"
            )

        if counts["employed"] != EXPECTED_EMPLOYED:
            raise AssertionError(
                f"Foglalkoztatottak: {counts['employed']}"
            )

        temporary.replace(OUTPUT)

    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    print("\nKÉSZ")
    print("Ágensek:", counts["agents"])
    print("Foglalkoztatottak:", counts["employed"])
    print("Kimenet:", OUTPUT)
    print("Flat kalibráció: NEM történt")


if __name__ == "__main__":
    main()
